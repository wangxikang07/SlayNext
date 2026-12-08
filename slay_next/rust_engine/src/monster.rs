// Monster definitions and intentions strictly aligned with Slay the Spire decompiled source.

use rand::RngCore;
use rand_xoshiro::Xoshiro256PlusPlus;
use crate::card::Card;

// `Debug` is HAND-WRITTEN, not derived, and that is load-bearing: the derived
// name of a compound variant ("AttackDefend") is NOT the name the snapshot
// channel speaks. The Python/mod side serialises the Java `Intent` enum, whose
// compound variants are underscore-separated, and `sync::parse_intent` matches
// on exactly those ("ATTACK_DEFEND", "ATTACK_DEBUFF", "ATTACK_BUFF"). With the
// derive, `format!("{:?}", intent)` produced "AttackDefend", whose uppercase
// ("ATTACKDEFEND") matched none of parse_intent's arms and fell through to
// `Intent::Unknown` — so an injected Thrash landed as Unknown and the injected
// battle lost the attack tee entirely (obs dim 47 zero, and dim 44/intent_damage
// gated off because the reconstructed intent no longer read as attacking).
// Exposed by the JawWorm rewrite: the pre-branch `turn % 20` arm only ever
// telegraphed the single-word variants Attack/Buff/Defend, so the round-trip
// defect stayed latent until Thrash (ATTACK_DEFEND) could actually be telegraphed.
//
// Writing the Java name here makes `format!("{:?}", intent)` a valid
// `parse_intent` input for EVERY variant, which is exactly the pairing the sync
// oracle `injected_state_encodes_identically` pins.
impl std::fmt::Debug for Intent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Intent::Attack => "ATTACK",
            Intent::Defend => "DEFEND",
            Intent::Buff => "BUFF",
            Intent::Debuff => "DEBUFF",
            Intent::AttackDefend => "ATTACK_DEFEND",
            Intent::AttackBuff => "ATTACK_BUFF",
            Intent::AttackDebuff => "ATTACK_DEBUFF",
            Intent::Sleep => "SLEEP",
            Intent::Stun => "STUN",
            Intent::Unknown => "UNKNOWN",
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    Attack,
    Defend,
    Buff,
    Debuff,
    AttackDefend,
    AttackBuff,
    AttackDebuff,
    Sleep,
    Stun,
    Unknown,
}

use std::sync::Arc;

/// Champ.java move bytes. `move_idx`/`last_move` carry the SAME ids as the
/// decompiled source so `lastMove(...)` rules map 1:1 (AbstractMonster.setMove
/// pushes the newly telegraphed move into moveHistory, which is what
/// `Monster::record_move` mirrors).
pub const CHAMP_HEAVY_SLASH: u8 = 1;
pub const CHAMP_DEFENSIVE_STANCE: u8 = 2;
pub const CHAMP_EXECUTE: u8 = 3;
pub const CHAMP_FACE_SLAP: u8 = 4;
pub const CHAMP_GLOAT: u8 = 5;
pub const CHAMP_TAUNT: u8 = 6;
pub const CHAMP_ANGER: u8 = 7;
/// Champ constants (ascension 0): Slap 12 / Slash 16 / Execute 10 x 2 /
/// forge 15 Block + Metallicize 5 (<= 2 times) / Gloat +2 Str / Anger +6 Str.
pub(crate) const CHAMP_STR_AMT: i32 = 2;
pub(crate) const CHAMP_ANGER_STR_AMT: i32 = 6;
pub(crate) const CHAMP_FORGE_AMT: i32 = 5;
pub(crate) const CHAMP_FORGE_BLOCK: i32 = 15;

/// BronzeAutomaton.java move bytes (FLAIL 1 / HYPER_BEAM 2 / STUNNED 3 /
/// SPAWN_ORBS 4 / BOOST 5), same rationale as the Champ ids above.
pub const AUTO_FLAIL: u8 = 1;
pub const AUTO_HYPER_BEAM: u8 = 2;
pub const AUTO_STUNNED: u8 = 3;
pub const AUTO_SPAWN_ORBS: u8 = 4;
pub const AUTO_BOOST: u8 = 5;
/// BronzeAutomaton constants (ascension 0): Flail 7 x 2 / HYPERBEAM 45 /
/// Boost +3 Str + 9 Block.
pub(crate) const AUTO_FLAIL_DMG: i32 = 7;
pub(crate) const AUTO_BEAM_DMG: i32 = 45;
pub(crate) const AUTO_BOOST_STR: i32 = 3;
pub(crate) const AUTO_BOOST_BLOCK: i32 = 9;
/// Both Champ and BronzeAutomaton only reach HYPERBEAM / the Taunt+X cycle
/// through this counter (numTurns in the decompiled sources).
pub(crate) const AUTO_BEAM_TURN: i32 = 4;
pub(crate) const CHAMP_TAUNT_TURN: i32 = 4;

/// BronzeOrb.java move bytes (BEAM 1 / SUPPORT_BEAM 2 / STASIS 3)
pub const AUTO_ORB_BEAM: u8 = 1;
pub const AUTO_ORB_SUPPORT: u8 = 2;
pub const AUTO_ORB_STASIS: u8 = 3;
pub(crate) const AUTO_ORB_BEAM_DMG: i32 = 8;
pub(crate) const AUTO_ORB_SUPPORT_BLOCK: i32 = 12;

#[derive(Debug, Clone, Eq)]
pub struct MonsterName(pub Arc<str>);

impl MonsterName {
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::ops::Deref for MonsterName {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        &self.0
    }
}

impl<T: ?Sized + AsRef<str>> PartialEq<T> for MonsterName {
    #[inline]
    fn eq(&self, other: &T) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl AsRef<str> for MonsterName {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for MonsterName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", &self.0)
    }
}

impl From<&str> for MonsterName {
    #[inline]
    fn from(s: &str) -> Self {
        MonsterName(Arc::from(s))
    }
}

impl From<String> for MonsterName {
    #[inline]
    fn from(s: String) -> Self {
        MonsterName(Arc::from(s))
    }
}

impl From<Arc<str>> for MonsterName {
    #[inline]
    fn from(a: Arc<str>) -> Self {
        MonsterName(a)
    }
}

#[derive(Debug, Clone)]
pub struct Monster {
    pub name: MonsterName,
    pub current_hp: i32,
    pub max_hp: i32,
    pub block: i32,
    pub strength: i32,
    pub vulnerable: i32,
    pub weak: i32,
    pub metallicize: i32,
    pub ritual: i32,
    pub barricade: bool,
    pub artifact: i32,
    pub thorns: i32,
    pub poison: i32,
    pub curl_up: i32,
    pub spore_cloud: i32,
    pub enrage: i32,
    pub flight: i32,
    pub plated_armor: i32,
    pub malleable: i32,
    pub intangible: i32,
    pub painful_stabs: bool,
    pub curiosity: bool,
    pub curiosity_amt: i32,
    pub time_warp: bool,
    pub corpse_explosion: bool,
    pub talk_to_the_hand: i32,
    pub lock_on: i32,
    pub hex_orb_count: i32,
    pub intent: Intent,
    pub intent_damage: i32,
    pub intent_hits: i32,
    pub intent_block: i32,
    pub intent_slimed: i32,
    pub turn: i32,
    pub move_idx: u8,
    pub last_move: u8,
    pub second_last_move: u8,
    pub missing_ally_hp: i32,
    pub alive: bool,
    pub is_boss: bool,
    pub is_elite: bool,
    // Per-monster counters mirroring the decompiled sources' own private fields
    // (audit §1.5 misc_info channel: the mod reports them, the engine must use
    // them so an injected monster continues its REAL chain, not a fresh one):
    //   * Champ / BronzeAutomaton: `numTurns`
    //   * GremlinWizard: `currentCharge`; Spiker: `thornsCount`
    //   * move-table audit 2026-10-02 — the remaining five reuses (each is a
    //     different private field in a different source file, and none of them is
    //     read back by sync.rs, so there is no injection conflict):
    //       Looter / Mugger: `slashCount`   (Looter.java:52 / Mugger.java:50)
    //       Nemesis:         `scytheCooldown` (Nemesis.java:48)
    //       WrithingMass:    `usedMegaDebuff` (the once-per-fight Parasite latch)
    //   the advancing semantics live in each roll_intent arm; game.rs only
    //   advances Spiker's copy, when the Spike EXECUTES (Spiker.java:86).
    // hex_orb_count carries the same role for BookOfStabbing (stabCount) and for
    // the Guardian's mode-ring position (see roll_intent).
    pub num_turns: i32,
    pub charge_count: i32,
    // Champ-only forge state (Champ.java: forgeTimes / forgeThreshold = 2).
    pub forge_count: i32,
    pub forge_threshold: i32,
    // Per-monster rolled damage (LouseNormal/LouseDefensive `biteDamage`,
    // Darkling `nipDmg` — monsterHpRng-rolled at construction in the real game,
    // unknowable from hp_scale). 0 = use the table constant.
    pub rolled_damage: i32,
    // BronzeOrb.java `usedStasis`: Stasis is a one-shot card steal.
    pub used_stasis: bool,
    // fidelity8: damage taken since the monster's last action. Drives GremlinWarrior
    // "Angry" (+Str when attacked) and TheGuardian's defensive-mode shift threshold.
    pub damage_since_act: i32,
    pub angry: i32,
    pub guardian_threshold: i32,
    pub flight_max: i32,
    pub used_entangle: bool,
    pub phase2: bool,
    pub stasis_card: Option<Card>,
    pub half_dead: bool,
    pub reincarnation_turns: i32,
    pub num_alive_minions: usize,
    pub beat_of_death: i32,
    pub invincible: i32,
    pub invincible_max: i32,
    pub slow: i32,
    pub shackled: i32,
    pub explosive: i32,
    pub fading: i32,
    pub shifting: bool,
    pub regen: i32,
    pub is_minion: bool,
    pub ascension_level: u8,
    pub pre_roll: Option<MonsterPreRoll>,
    pub intent_locked_midturn: bool,
    pub strength_up: i32,
    pub ritual_skip_first: bool,
    pub burn_upgraded: bool,
    pub slot_idx: usize,
    pub player_constricted: bool,
    pub can_spawn_dagger: bool,
    pub hard_mode: bool,
    pub life_link: bool,
    pub thievery: i32,
    pub has_split: bool,
    pub unawakened: bool,
    pub has_stasis_power: bool,
    pub reactive: bool,
    pub back_attack: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct MonsterPreRoll {
    pub turn: i32,
    pub player_hp: i32,
    pub hp_at_roll: i32,
    pub move_idx: u8,
    pub last_move: u8,
    pub second_last_move: u8,
    pub hex_orb_count: i32,
    pub num_turns: i32,
    pub charge_count: i32,
    pub forge_count: i32,
    pub used_stasis: bool,
    pub used_entangle: bool,
    pub phase2: bool,
    pub intangible: i32,
    pub metallicize: i32,
    pub num_alive_minions: usize,
    pub missing_ally_hp: i32,
    pub player_constricted: bool,
    pub can_spawn_dagger: bool,
}

impl MonsterPreRoll {
    #[inline]
    pub fn capture(m: &Monster, player_hp: i32) -> Self {
        Self {
            turn: m.turn,
            player_hp,
            hp_at_roll: m.current_hp,
            move_idx: m.move_idx,
            last_move: m.last_move,
            second_last_move: m.second_last_move,
            hex_orb_count: m.hex_orb_count,
            num_turns: m.num_turns,
            charge_count: m.charge_count,
            forge_count: m.forge_count,
            used_stasis: m.used_stasis,
            used_entangle: m.used_entangle,
            phase2: m.phase2,
            intangible: m.intangible,
            metallicize: m.metallicize,
            num_alive_minions: m.num_alive_minions,
            missing_ally_hp: m.missing_ally_hp,
            player_constricted: m.player_constricted,
            can_spawn_dagger: m.can_spawn_dagger,
        }
    }
}

impl Monster {
    #[inline]
    pub fn is_minion_name(&self) -> bool {
        self.is_minion
            || matches!(
                self.name.as_str(),
                "Dagger" | "BronzeOrb" | "TorchHead"
            )
    }

    /// Construct Act-3 `JawWormHorde` JawWorm (`hardMode = true`, JawWorm.java:96-102).
    pub fn new_jaw_worm_hard_mode(ascension_level: u8, rng: &mut Xoshiro256PlusPlus) -> Self {
        let mut m = Self::new_unrolled_with_ascension("JawWorm", 1.0, ascension_level, rng);
        m.hard_mode = true;
        let bellow_str = if ascension_level >= 17 {
            5
        } else if ascension_level >= 2 {
            4
        } else {
            3
        };
        let bellow_blk = if ascension_level >= 17 { 9 } else { 6 };
        m.strength += bellow_str;
        m.block += bellow_blk;
        m.roll_intent(80, rng);
        m
    }

    /// Construct a monster with species stats and pre-battle powers WITHOUT rolling turn-0 intent.
    pub fn new_unrolled(name: &str, hp_scale: f32, rng: &mut Xoshiro256PlusPlus) -> Self {
        Self::new_unrolled_with_ascension(name, hp_scale, 0, rng)
    }

    pub fn new_unrolled_with_ascension(
        name: &str,
        hp_scale: f32,
        ascension_level: u8,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Self {
        let a = ascension_level;
        let (is_elite, is_boss) = match name {
            "GremlinNob" | "Lagavulin"
            | "Sentries" | "Sentry_Left" | "Sentry_Right" | "Sentry_Mid"
            | "BookOfStabbing" | "GremlinLeader" | "Taskmaster" | "SlaverBoss"
            | "Nemesis" | "GiantHead" | "Reptomancer"
            | "SpireShield" | "SpireSpear" => (true, false),

            "SlimeBoss" | "TheGuardian" | "Hexaghost"
            | "Champ" | "BronzeAutomaton" | "Bronze Automaton" | "Automaton"
            | "TheCollector" | "Collector"
            | "TimeEater" | "AwakenedOne" | "Donu" | "Deca"
            | "CorruptHeart" => (false, true),

            _ => (false, false),
        };

        // Exact bytecode-verified HP ranges across A0-A20 (all 65 STS monsters).
        let exact_band: Option<(i32, i32)> = match name {
            // === Act 1 (Exordium) ===
            "Cultist" => Some(if a >= 7 { (50, 56) } else { (48, 54) }),
            "JawWorm" => Some(if a >= 7 { (42, 46) } else { (40, 44) }),
            "LouseNormal" => Some(if a >= 7 { (11, 16) } else { (10, 15) }),
            "LouseDefensive" => Some(if a >= 7 { (12, 18) } else { (11, 17) }),
            "AcidSlime_S" => Some(if a >= 7 { (9, 13) } else { (8, 12) }),
            "AcidSlime_M" => Some(if a >= 7 { (29, 34) } else { (28, 32) }),
            "AcidSlime_L" => Some(if a >= 7 { (68, 72) } else { (65, 69) }),
            "SpikeSlime_S" => Some(if a >= 7 { (11, 15) } else { (10, 14) }),
            "SpikeSlime_M" => Some(if a >= 7 { (29, 34) } else { (28, 32) }),
            "SpikeSlime_L" => Some(if a >= 7 { (67, 73) } else { (64, 70) }),
            "SlaverRed" => Some(if a >= 7 { (48, 52) } else { (46, 50) }),
            "SlaverBlue" => Some(if a >= 7 { (48, 52) } else { (46, 50) }),
            "FungiBeast" => Some(if a >= 7 { (24, 28) } else { (22, 28) }),
            "Looter" => Some(if a >= 7 { (46, 50) } else { (44, 48) }),
            "GremlinWarrior" => Some(if a >= 7 { (21, 25) } else { (20, 24) }),
            "GremlinThief" => Some(if a >= 7 { (11, 15) } else { (10, 14) }),
            "GremlinFat" => Some(if a >= 7 { (14, 18) } else { (13, 17) }),
            "GremlinTsundere" => Some(if a >= 7 { (13, 17) } else { (12, 15) }),
            "GremlinWizard" => Some(if a >= 7 { (22, 26) } else { (21, 25) }),
            "GremlinNob" => Some(if a >= 8 { (85, 90) } else { (82, 86) }),
            "Lagavulin" => Some(if a >= 8 { (112, 115) } else { (109, 111) }),
            "Sentries" | "Sentry_Left" | "Sentry_Right" | "Sentry_Mid" => {
                Some(if a >= 8 { (39, 45) } else { (38, 42) })
            }
            "SlimeBoss" => Some(if a >= 9 { (150, 150) } else { (140, 140) }),
            "TheGuardian" => Some(if a >= 9 { (250, 250) } else { (240, 240) }),
            "Hexaghost" => Some(if a >= 9 { (264, 264) } else { (250, 250) }),

            // === Act 2 (TheCity) ===
            "BanditBear" => Some(if a >= 7 { (40, 44) } else { (38, 42) }),
            "BanditLeader" => Some(if a >= 7 { (37, 41) } else { (35, 39) }),
            "BanditPointy" | "BanditChild" => Some(if a >= 7 { (34, 34) } else { (30, 30) }),
            "Byrd" => Some(if a >= 7 { (26, 33) } else { (25, 31) }),
            "Centurion" => Some(if a >= 7 { (78, 83) } else { (76, 80) }),
            "Chosen" => Some(if a >= 7 { (98, 103) } else { (95, 99) }),
            "Healer" | "Mystic" => Some(if a >= 7 { (50, 58) } else { (48, 56) }),
            "Mugger" => Some(if a >= 7 { (50, 54) } else { (48, 52) }),
            "Shelled Parasite" | "ShelledParasite" => Some(if a >= 7 { (70, 75) } else { (68, 72) }),
            "SnakePlant" => Some(if a >= 7 { (78, 82) } else { (75, 79) }),
            "Snecko" => Some(if a >= 7 { (120, 125) } else { (114, 120) }),
            "SphericGuardian" => Some((20, 20)), // Fixed 20 at A0-A20
            "BookOfStabbing" => Some(if a >= 8 { (168, 172) } else { (160, 164) }),
            "GremlinLeader" => Some(if a >= 8 { (145, 155) } else { (140, 148) }),
            "Taskmaster" | "SlaverBoss" => Some(if a >= 8 { (57, 64) } else { (54, 60) }),
            "Champ" => Some(if a >= 9 { (440, 440) } else { (420, 420) }),
            "BronzeAutomaton" | "Bronze Automaton" | "Automaton" => {
                Some(if a >= 9 { (320, 320) } else { (300, 300) })
            }
            "TheCollector" | "Collector" => Some(if a >= 9 { (300, 300) } else { (282, 282) }),
            "BronzeOrb" => Some(if a >= 9 { (54, 60) } else { (52, 58) }),
            "TorchHead" => Some(if a >= 9 { (40, 45) } else { (38, 40) }),

            // === Act 3 (TheBeyond) ===
            "Darkling" => Some(if a >= 7 { (50, 59) } else { (48, 56) }),
            "Exploder" => Some(if a >= 7 { (30, 35) } else { (30, 30) }),
            "Maw" => Some((300, 300)), // Fixed 300 at A0-A20
            "OrbWalker" => Some(if a >= 7 { (92, 102) } else { (90, 96) }),
            "Repulsor" => Some(if a >= 7 { (31, 38) } else { (29, 35) }),
            "Spiker" => Some(if a >= 7 { (44, 60) } else { (42, 56) }),
            "SpireGrowth" | "Serpent" => Some(if a >= 7 { (190, 190) } else { (170, 170) }),
            "Transient" => Some((999, 999)), // Fixed 999 at A0-A20
            "WrithingMass" => Some(if a >= 7 { (175, 175) } else { (160, 160) }),
            "GiantHead" => Some(if a >= 8 { (520, 520) } else { (500, 500) }),
            "Nemesis" => Some(if a >= 8 { (200, 200) } else { (185, 185) }),
            "Reptomancer" => Some(if a >= 8 { (190, 200) } else { (180, 190) }),
            "Dagger" => Some((20, 25)), // Fixed 20..=25 at A0-A20
            "TimeEater" => Some(if a >= 9 { (480, 480) } else { (456, 456) }),
            "AwakenedOne" => Some(if a >= 9 { (320, 320) } else { (300, 300) }),
            "Donu" | "Deca" => Some(if a >= 9 { (265, 265) } else { (250, 250) }),

            // === Act 4 (TheEnding) ===
            "SpireShield" => Some(if a >= 8 { (125, 125) } else { (110, 110) }),
            "SpireSpear" => Some(if a >= 8 { (180, 180) } else { (160, 160) }),
            "CorruptHeart" => Some(if a >= 9 { (800, 800) } else { (750, 750) }),

            _ => None,
        };

        let final_hp = if let Some((lo, hi)) = exact_band {
            let span = (hi - lo + 1).max(1) as u32;
            let raw_hp = (lo + (rng.next_u32() % span) as i32).max(1);
            if (hp_scale - 1.0).abs() > 1e-4 {
                ((raw_hp as f32) * hp_scale).round().max(1.0) as i32
            } else {
                raw_hp
            }
        } else {
            let scaled = (45.0 * hp_scale).max(1.0) as i32;
            let band = ((scaled as f32) * 0.03).round().max(1.0) as i32;
            let lo = (scaled - band).max(1);
            let hi = scaled + band;
            let raw_hp = (lo + (rng.next_u32() % (hi - lo + 1).max(1) as u32) as i32).max(1);
            if is_boss && a >= 9 {
                ((raw_hp as f32) * 1.07).ceil() as i32
            } else if !is_elite && a >= 7 {
                ((raw_hp as f32) * 1.07).ceil() as i32
            } else if is_elite && a >= 8 {
                ((raw_hp as f32) * 1.08).ceil() as i32
            } else {
                raw_hp
            }
        };
        let mut m = Self {
            name: MonsterName::from(name),
            current_hp: final_hp,
            max_hp: final_hp,
            block: 0,
            strength: 0,
            vulnerable: 0,
            weak: 0,
            metallicize: 0,
            ritual: 0,
            barricade: false,
            artifact: 0,
            thorns: 0,
            poison: 0,
            curl_up: 0,
            spore_cloud: 0,
            enrage: 0,
            flight: 0,
            plated_armor: 0,
            malleable: 0,
            intangible: 0,
            painful_stabs: false,
            curiosity: false,
            curiosity_amt: 0,
            time_warp: false,
            corpse_explosion: false,
            talk_to_the_hand: 0,
            lock_on: 0,
            hex_orb_count: 0,
            intent: Intent::Attack,
            intent_damage: 6,
            intent_hits: 1,
            intent_block: 0,
            intent_slimed: 0,
            turn: 0,
            move_idx: 0,
            last_move: 255,
            second_last_move: 255,
            missing_ally_hp: 0,
            alive: true,
            is_boss,
            is_elite,
            num_turns: 0,
            charge_count: 0,
            forge_count: 0,
            forge_threshold: 0,
            rolled_damage: 0,
            used_stasis: false,
            damage_since_act: 0,
            angry: 0,
            guardian_threshold: 30,
            flight_max: 0,
            used_entangle: false,
            phase2: false,
            stasis_card: None,
            half_dead: false,
            reincarnation_turns: 0,
            num_alive_minions: 2,
            beat_of_death: 0,
            invincible: 0,
            invincible_max: 0,
            slow: 0,
            shackled: 0,
            explosive: 0,
            fading: 0,
            shifting: false,
            regen: 0,
            is_minion: matches!(name, "BronzeOrb" | "TorchHead" | "Dagger"),
            ascension_level,
            pre_roll: None,
            intent_locked_midturn: false,
            strength_up: 0,
            ritual_skip_first: false,
            burn_upgraded: false,
            slot_idx: 0,
            player_constricted: false,
            can_spawn_dagger: true,
            hard_mode: false,
            life_link: false,
            thievery: 0,
            has_split: false,
            unawakened: false,
            has_stasis_power: false,
            reactive: false,
            back_attack: false,
        };

        // Specific starting powers strictly matching desktop-1.0.jar bytecode (A0-A20).
        if name == "SphericGuardian" {
            m.barricade = true;
            m.block = 40;
            m.artifact = 3;
        } else if name == "Lagavulin" {
            m.metallicize = 8;
            m.block = 8; // Lagavulin.java usePreBattleAction: GainBlockAction(8) + Metallicize(8)
            m.intent = Intent::Sleep;
        } else if name == "Spiker" {
            m.thorns = if a >= 17 { 7 } else if a >= 2 { 4 } else { 3 };
        } else if name == "GremlinWarrior" {
            m.angry = if a >= 17 { 2 } else { 1 };
        } else if name.starts_with("Sentry") {
            m.artifact = 1; // Sentry.java: always 1 Artifact across A0-A20
        } else if name == "LouseNormal" || name == "LouseDefensive" {
            let (clo, chi) = if a >= 17 {
                (9, 12)
            } else if a >= 7 {
                (4, 8)
            } else {
                (3, 7)
            };
            m.curl_up = clo + (rng.next_u32() % (chi - clo + 1) as u32) as i32;
            let (dlo, dhi) = if a >= 2 { (6, 8) } else { (5, 7) };
            m.rolled_damage = dlo + (rng.next_u32() % (dhi - dlo + 1) as u32) as i32;
        } else if name == "FungiBeast" {
            m.spore_cloud = 2;
        } else if name == "Byrd" {
            let flight_stacks = if a >= 17 { 4 } else { 3 };
            m.flight = flight_stacks;
            m.flight_max = flight_stacks;
        } else if name == "Shelled Parasite" || name == "ShelledParasite" {
            m.plated_armor = 14;
            m.block = 14;
        } else if name == "SnakePlant" || name == "WrithingMass" {
            m.malleable = 3;
            if name == "WrithingMass" {
                m.reactive = true;
            }
        } else if name == "BookOfStabbing" {
            m.painful_stabs = true;
            m.hex_orb_count = 1; // stabCount starts at 1
        } else if name == "GremlinWizard" {
            m.charge_count = 1; // currentCharge starts at 1
        } else if name == "Champ" {
            m.forge_threshold = 2;
        } else if name == "BronzeAutomaton" || name == "Bronze Automaton" || name == "Automaton" {
            m.artifact = 3;
        } else if name == "Donu" || name == "Deca" {
            m.artifact = if a >= 19 { 3 } else { 2 };
        } else if name == "TheGuardian" {
            m.guardian_threshold = if a >= 19 { 40 } else if a >= 9 { 35 } else { 30 };
        } else if name == "SlimeBoss" || name == "AcidSlime_L" || name == "SpikeSlime_L" {
            m.has_split = true;
        } else if name == "Looter" || name == "Mugger" {
            m.thievery = if a >= 17 { 20 } else { 15 };
        } else if name == "Darkling" {
            m.life_link = true;
            let (dlo, dhi) = if a >= 2 { (9, 13) } else { (7, 11) };
            m.rolled_damage = dlo + (rng.next_u32() % (dhi - dlo + 1) as u32) as i32;
        } else if name == "OrbWalker" {
            m.strength_up = if a >= 17 { 5 } else { 3 };
        } else if name == "Exploder" {
            m.explosive = 3;
        } else if name == "Transient" {
            m.shifting = true;
            m.fading = if a >= 17 { 6 } else { 5 };
        } else if name == "AwakenedOne" {
            m.regen = if a >= 19 { 15 } else { 10 };
            m.curiosity = true;
            m.curiosity_amt = if a >= 19 { 2 } else { 1 };
            m.unawakened = true;
            if a >= 4 {
                m.strength += 2;
            }
        } else if name == "TimeEater" {
            m.time_warp = true;
        } else if name == "CorruptHeart" {
            m.beat_of_death = if a >= 19 { 2 } else { 1 };
            let inv = if a >= 19 { 200 } else { 300 };
            m.invincible = inv;
            m.invincible_max = inv;
        } else if name == "SpireShield" || name == "SpireSpear" {
            m.artifact = if a >= 18 { 2 } else { 1 };
        }

        // Order matters and is fixed: HP first, then pre-battle rolls, then intent roll.
        m
    }

    pub fn new(name: &str, hp_scale: f32, rng: &mut Xoshiro256PlusPlus) -> Self {
        Self::new_with_ascension(name, hp_scale, 0, rng)
    }

    pub fn new_with_ascension(
        name: &str,
        hp_scale: f32,
        ascension_level: u8,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Self {
        let mut m = Self::new_unrolled_with_ascension(name, hp_scale, ascension_level, rng);
        m.roll_intent(80, rng);
        m
    }

    #[inline]
    pub fn last_move(&self, m: u8) -> bool {
        self.last_move == m
    }

    #[inline]
    pub fn last_move_before(&self, m: u8) -> bool {
        self.second_last_move == m
    }

    #[inline]
    pub fn last_two_moves(&self, m: u8) -> bool {
        self.last_move == m && self.second_last_move == m
    }

    #[inline]
    pub fn record_move(&mut self, m: u8) {
        self.second_last_move = self.last_move;
        self.last_move = m;
        self.move_idx = m;
    }

    /// Records `(last_move, second_last_move)` without modifying `self.move_idx`,
    /// for legacy state-machine monsters whose `move_idx` stores phase/stance
    /// (`Lagavulin`, `TheGuardian`).
    #[inline]
    pub fn push_move_history(&mut self, m: u8) {
        self.second_last_move = self.last_move;
        self.last_move = m;
    }

    /// Returns strictly public `(last_move, second_last_move)`.
    /// Under Runic Dome (`hide_intent = true`), reads from `pre_roll` so the
    /// hidden current-turn move rolled inside `roll_intent_body` never leaks.
    #[inline]
    pub fn public_move_history(&self, hide_intent: bool) -> (u8, u8) {
        if hide_intent {
            if let Some(p) = self.pre_roll {
                return (p.last_move, p.second_last_move);
            }
        }
        (self.last_move, self.second_last_move)
    }

    pub fn num_alive_minions(&self) -> usize {
        self.num_alive_minions
    }

    pub fn roll_intent_with_minions(&mut self, player_hp: i32, num_minions: usize, rng: &mut Xoshiro256PlusPlus) {
        self.num_alive_minions = num_minions;
        self.roll_intent(player_hp, rng);
    }

    pub fn trigger_champ_limit_break(&mut self) {
        if !self.phase2 {
            self.phase2 = true;
            self.intent = Intent::Buff;
            self.intent_damage = 0;
            self.intent_hits = 0;
            self.intent_block = 0;
            self.move_idx = CHAMP_ANGER;
            self.record_move(CHAMP_ANGER);
        }
    }

    pub fn take_damage(&mut self, dmg: i32) -> i32 {
        self.take_damage_with_options(dmg, false).0
    }

    /// Apply damage to this monster, optionally raising unblocked damage `1..=4` to `5` (`TheBoot`).
    /// Returns `(hp_dealt, broke_block)`.
    pub fn take_damage_with_options(&mut self, dmg: i32, has_boot: bool) -> (i32, bool) {
        let (dealt, broke_block, _) = self.take_damage_with_options_ext(dmg, has_boot, false);
        (dealt, broke_block)
    }

    /// Extended damage application supporting deferred `Curl Up` / `Malleable` block
    /// during multi-hit card execution. Returns `(hp_dealt, broke_block, deferred_block)`.
    pub fn take_damage_with_options_ext(
        &mut self,
        mut dmg: i32,
        has_boot: bool,
        defer_reactive_block: bool,
    ) -> (i32, bool, i32) {
        if !self.alive || dmg <= 0 {
            return (0, false, 0);
        }
        if self.intangible > 0 {
            dmg = 1;
        }
        if self.flight > 0 {
            dmg = dmg / 2;
            if dmg <= 0 {
                return (0, false, 0);
            }
        }
        let had_block = self.block > 0;
        let mut broke_block = false;
        if self.block > 0 {
            if self.block >= dmg {
                self.block -= dmg;
                broke_block = had_block && self.block == 0;
                return (0, broke_block, 0);
            } else {
                dmg -= self.block;
                self.block = 0;
                broke_block = true;
            }
        }
        if has_boot && (1..=4).contains(&dmg) {
            dmg = 5;
        }
        let prev_hp = self.current_hp;
        let mut deferred_blk = 0i32;
        let survived_hit = dmg > 0 && dmg < prev_hp;
        // Trigger Curl Up / Malleable only on non-lethal direct hits (`dmg < prev_hp`).
        if survived_hit && self.curl_up > 0 {
            if defer_reactive_block {
                deferred_blk += self.curl_up;
            } else {
                self.block += self.curl_up;
            }
            self.curl_up = 0;
        }
        if survived_hit && self.malleable > 0 {
            if defer_reactive_block {
                deferred_blk += self.malleable;
            } else {
                self.block += self.malleable;
            }
            self.malleable += 1;
        }
        // Flight (Byrd): loses 1 stack on taking unblocked damage; when 0, falls and is stunned.
        if self.flight > 0 {
            self.flight -= 1;
            if self.flight == 0 {
                self.intent = Intent::Stun;
                self.intent_damage = 0;
                self.intent_hits = 0;
                self.intent_block = 0;
                self.move_idx = 4; // Grounded Stun
                self.intent_locked_midturn = true;
            }
        }
        // Plated Armor: decrements on taking unblocked HP damage; when reaches 0 on Shelled Parasite, triggers Armor Break STUN
        if self.plated_armor > 0 {
            self.plated_armor -= 1;
            if self.plated_armor == 0 && (self.name == "Shelled Parasite" || self.name == "ShelledParasite") {
                self.intent = Intent::Stun;
                self.intent_damage = 0;
                self.intent_hits = 0;
                self.intent_block = 0;
                self.move_idx = 4; // Armor Break Stun
                self.intent_locked_midturn = true;
            }
        }
        // Angry (Gremlin Warrior): immediately gains Strength whenever hit
        if self.angry > 0 {
            self.strength += self.angry;
        }

        // Awakened One Rebirth: if lethal damage in Phase 1 (curiosity is true), enters rebirth animation!
        // Decompiled AwakenedOne.java:280-305: halfDead = true, cleanses debuffs and powers, intent becomes UNKNOWN (0 dmg).
        // Rebirth takes full monster turn (0 damage), then next turn it attacks with Dark Echo (40 dmg).
        if self.name == "AwakenedOne" && self.curiosity && prev_hp <= dmg {
            let dealt = dmg.min(prev_hp);
            self.curiosity = false;
            self.curiosity_amt = 0;
            self.alive = false;
            self.half_dead = true;
            self.current_hp = 0;
            self.vulnerable = 0;
            self.weak = 0;
            self.poison = 0;
            if self.strength < 0 {
                self.strength = 0;
            }
            self.shackled = 0;
            self.intent = Intent::Unknown;
            self.intent_damage = 0;
            self.intent_hits = 0;
            self.intent_block = 0;
            self.move_idx = 3; // Rebirth animation move (0 damage)
            self.intent_locked_midturn = true;
            self.damage_since_act = 0;
            return (dealt, broke_block, deferred_blk);
        }

        // Shifting Power: unblocked attack damage reduces Strength (and restores via Shackled if synced)
        if (self.name == "Transient" || self.shifting) && dmg > 0 {
            self.strength -= dmg;
            if self.shifting {
                self.shackled += dmg;
            }
        }

        // Invincible (The Corrupt Heart): caps total HP damage taken per turn
        if self.invincible_max > 0 {
            let capped = dmg.min(self.invincible);
            self.invincible -= capped;
            dmg = capped;
            if dmg <= 0 {
                return (0, broke_block, deferred_blk);
            }
        }

        let dealt = dmg.min(prev_hp);
        self.current_hp = (prev_hp - dealt).max(0);
        self.damage_since_act += dealt;


        // Slime Boss mid-turn interrupt & split state
        if self.name == "SlimeBoss" && self.current_hp > 0 && self.current_hp <= self.max_hp / 2 && self.move_idx != 3 {
            self.move_idx = 3;
            self.intent = Intent::Unknown; // Split (cancels Slam)
            self.intent_damage = 0;
            self.intent_hits = 0;
            self.intent_block = 0;
            self.intent_locked_midturn = true;
        }
        if (self.name == "AcidSlime_L" || self.name == "SpikeSlime_L")
            && self.current_hp > 0 && self.current_hp <= self.max_hp / 2 && self.move_idx != 3 {
            self.move_idx = 3;
            self.intent = Intent::Unknown; // Split
            self.intent_damage = 0;
            self.intent_hits = 0;
            self.intent_block = 0;
            self.intent_locked_midturn = true;
        }
        // fidelity14 Guardian verdict V2 (decompiled TheGuardian.damage()
        // override): the mode shift fires MID-PLAYER-TURN the instant the
        // cumulative HP loss crosses the threshold — +20 block and the intent
        // flips to Close Up (BUFF) immediately, CANCELLING the scheduled open
        // attack. The old sim only shifted at roll_intent (monster turn), so
        // the pending 32-damage Bash still landed and the mid-turn roll-up
        // observation never existed in training. Sharp Hide is NOT armed here:
        // the real Close Up arms it when it EXECUTES (game.rs hook), so the
        // player's remaining attacks this turn do not reflect.
        if self.name == "TheGuardian" && self.move_idx == 0 && self.current_hp > 0
            && self.damage_since_act >= self.guardian_threshold {
            self.push_move_history(1);
            self.move_idx = 2;
            self.hex_orb_count = 0;
            self.guardian_threshold += 10; // decompiled: dmgThreshold += dmgThresholdIncrease
            self.block += 20;              // decompiled: DEFENSIVE_BLOCK = 20
            self.damage_since_act = 0;
            self.intent = Intent::Buff;    // Close Up telegraph, visible mid-turn
            self.intent_damage = 0;
            self.intent_hits = 0;
            self.intent_block = 0;
            self.intent_locked_midturn = true;
        }
        // Lagavulin startled awake by HP damage mid-turn (Lagavulin.java:191-196):
        // Shell opens, metallicize lost immediately, intent interrupted to STUN for current turn,
        // and move_idx set to 1 (awake) so next turn it begins its attack cycle.
        if self.name == "Lagavulin" && self.intent == Intent::Sleep && dmg > 0 {
            self.move_idx = 1;
            self.intent = Intent::Stun;
            self.intent_damage = 0;
            self.intent_hits = 0;
            self.intent_block = 0;
            self.metallicize = 0;
            self.hex_orb_count = 0;
            self.intent_locked_midturn = true;
        }
        if self.current_hp == 0 {
            if self.name == "Darkling" {
                self.alive = false;
                self.half_dead = true;
                self.reincarnation_turns = 2;
                // Darkling.damage(): powers.clear() on halfDead
                self.block = 0;
                self.strength = 0;
                self.vulnerable = 0;
                self.weak = 0;
                self.poison = 0;
                self.artifact = 0;
                self.thorns = 0;
                self.metallicize = 0;
                self.plated_armor = 0;
                self.ritual = 0;
                self.shackled = 0;
                self.talk_to_the_hand = 0;
                self.lock_on = 0;
                self.corpse_explosion = false;
                self.angry = 0;
                self.malleable = 0;
                self.intent = Intent::Unknown;
                self.intent_damage = 0;
                self.intent_hits = 0;
                self.intent_block = 0;
                self.intent_locked_midturn = true;
            } else {
                self.alive = false;
            }
        }
        (dealt, broke_block, deferred_blk)
    }

    /// Apply Poison / Thorns / HP_LOSS non-attack damage (does NOT trigger CurlUp / Angry /
    /// Malleable and is NOT halved by Flight, matching vanilla THORNS/HP_LOSS checks).
    pub fn take_non_attack_damage(&mut self, raw_dmg: i32, _is_thorns: bool) -> i32 {
        let saved_curl = self.curl_up;
        let saved_angry = self.angry;
        let saved_flight = self.flight;
        let saved_malleable = self.malleable;
        self.curl_up = 0;
        self.angry = 0;
        self.flight = 0;
        self.malleable = 0;
        let dealt = self.take_damage(raw_dmg);
        if !self.half_dead && self.alive {
            if self.curl_up == 0 {
                self.curl_up = saved_curl;
            }
            self.angry = saved_angry;
            if self.flight == 0 {
                self.flight = saved_flight;
            }
            if self.malleable == 0 {
                self.malleable = saved_malleable;
            }
        }
        dealt
    }

    pub fn apply_debuff(&mut self, is_vulnerable: bool, turns: i32) {
        if self.artifact > 0 {
            self.artifact -= 1;
            return;
        }
        if is_vulnerable {
            self.vulnerable += turns;
        } else {
            self.weak += turns;
        }
    }

    #[inline]
    fn apply_ascension_intent_scaling(&mut self) {
        let a = self.ascension_level;
        if a == 0 || self.intent_damage <= 0 {
            return;
        }
        // All 65 STS monsters handle exact bytecode A2/A3/A4 damage tables directly
        // inside roll_intent_body; generic scaling remains only for unknown test stubs.
        if matches!(
            self.name.as_str(),
            "Cultist" | "JawWorm" | "LouseNormal" | "LouseDefensive"
            | "AcidSlime_S" | "AcidSlime_M" | "AcidSlime_L"
            | "SpikeSlime_S" | "SpikeSlime_M" | "SpikeSlime_L"
            | "SlaverRed" | "SlaverBlue" | "FungiBeast" | "Looter" | "Mugger"
            | "GremlinWarrior" | "GremlinThief" | "GremlinFat" | "GremlinTsundere" | "GremlinWizard"
            | "GremlinNob" | "Lagavulin" | "Sentries" | "Sentry_Left" | "Sentry_Right" | "Sentry_Mid"
            | "SlimeBoss" | "TheGuardian" | "Hexaghost"
            | "BanditBear" | "BanditLeader" | "BanditPointy" | "BanditChild"
            | "Byrd" | "Centurion" | "Chosen" | "Healer" | "Mystic"
            | "Shelled Parasite" | "ShelledParasite" | "SnakePlant" | "Snecko" | "SphericGuardian"
            | "BookOfStabbing" | "GremlinLeader" | "Taskmaster" | "SlaverBoss"
            | "Champ" | "BronzeAutomaton" | "Bronze Automaton" | "Automaton"
            | "TheCollector" | "Collector" | "BronzeOrb" | "TorchHead"
            | "Darkling" | "Exploder" | "Maw" | "OrbWalker" | "Repulsor"
            | "Spiker" | "SpireGrowth" | "Serpent" | "Transient" | "WrithingMass"
            | "GiantHead" | "Nemesis" | "Reptomancer" | "Dagger"
            | "TimeEater" | "AwakenedOne" | "Donu" | "Deca"
            | "SpireShield" | "SpireSpear" | "CorruptHeart"
        ) {
            return;
        }
        let scale_atk = (a >= 2 && !self.is_elite && !self.is_boss)
            || (a >= 3 && self.is_elite)
            || (a >= 4 && self.is_boss);
        if scale_atk {
            self.intent_damage += (self.intent_damage / 10).max(1);
        }
    }

    pub fn roll_intent(&mut self, player_hp: i32, rng: &mut Xoshiro256PlusPlus) {
        if !self.alive {
            return;
        }
        self.pre_roll = Some(MonsterPreRoll::capture(self, player_hp));
        self.intent_locked_midturn = false;
        self.roll_intent_body(player_hp, rng);
        self.apply_ascension_intent_scaling();
    }

    /// Re-sample the current turn's hidden move conditioned strictly on public pre-roll
    /// state (used by MCTS/ISMCTS determinization when Runic Dome hides intents).
    pub fn resample_hidden_intent(&mut self, rng: &mut Xoshiro256PlusPlus) {
        if !self.alive || self.half_dead || self.intent_locked_midturn {
            return;
        }
        let snap = match self.pre_roll {
            Some(s) => s,
            None => return,
        };
        let saved_hp = self.current_hp;
        let saved_dmg_since = self.damage_since_act;
        let saved_minions = self.num_alive_minions;
        let saved_missing = self.missing_ally_hp;
        let saved_flight = self.flight;
        let saved_strength = self.strength;

        self.turn = snap.turn;
        self.current_hp = snap.hp_at_roll;
        self.move_idx = snap.move_idx;
        self.last_move = snap.last_move;
        self.second_last_move = snap.second_last_move;
        self.hex_orb_count = snap.hex_orb_count;
        self.num_turns = snap.num_turns;
        self.charge_count = snap.charge_count;
        self.forge_count = snap.forge_count;
        self.used_stasis = snap.used_stasis;
        self.used_entangle = snap.used_entangle;
        self.phase2 = snap.phase2;
        self.intangible = snap.intangible;
        self.metallicize = snap.metallicize;
        self.num_alive_minions = snap.num_alive_minions;
        self.missing_ally_hp = snap.missing_ally_hp;
        self.player_constricted = snap.player_constricted;
        self.can_spawn_dagger = snap.can_spawn_dagger;
        self.intent_damage = 0;
        self.intent_hits = 0;
        self.intent_block = 0;
        self.intent_slimed = 0;

        self.roll_intent_body(snap.player_hp, rng);
        self.apply_ascension_intent_scaling();

        self.current_hp = saved_hp;
        self.damage_since_act = saved_dmg_since;
        self.num_alive_minions = saved_minions;
        self.missing_ally_hp = saved_missing;
        self.flight = saved_flight;
        self.strength = saved_strength;
    }

    fn roll_intent_body(&mut self, player_hp: i32, rng: &mut Xoshiro256PlusPlus) {
        // intent_damage stores the RAW BASE damage only. Live Strength is added at
        // damage-resolution time (game.rs run_monster_turn) and at encoding time
        // (game.rs encode_state obs[44]). Previously strength was baked in here AND
        // re-added on resolution, double-counting it for every scaling monster.
        if !self.alive {
            return;
        }
        // Preserve cumulative Mode Shift damage across turns for TheGuardian.
        if self.name != "TheGuardian" {
            self.damage_since_act = 0;
        }
        let a = self.ascension_level;
        match self.name.as_str() {
            // ==================== ACT 1 ====================
            "Cultist" => {
                if self.turn == 0 {
                    self.intent = Intent::Buff; // Incantation (Ritual applied on execution with skipFirst=true)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(3);
                } else {
                    self.intent = Intent::Attack; // Dark Strike (6 across A0-A20)
                    self.intent_damage = 6;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                }
            }
            "JawWorm" => {
                let mk = if self.turn == 0 && !self.hard_mode {
                    1
                } else {
                    let num = rng.next_u32() % 100;
                    if num < 25 {
                        if self.last_move(1) {
                            if rng.next_u32() % 16 < 9 { 2 } else { 3 }
                        } else {
                            1
                        }
                    } else if num < 55 {
                        if self.last_two_moves(3) {
                            if rng.next_u32() % 1000 < 357 { 1 } else { 2 }
                        } else {
                            3
                        }
                    } else if self.last_move(2) {
                        if rng.next_u32() % 1000 < 416 { 1 } else { 3 }
                    } else {
                        2
                    }
                };
                match mk {
                    1 => {
                        self.intent = Intent::Attack; // Chomp 11 (A2+: 12)
                        self.intent_damage = if a >= 2 { 12 } else { 11 };
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    2 => {
                        self.intent = Intent::Buff; // Bellow (+3/4/5 Str, +6 Block, A17+: +9 Block)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = if a >= 17 { 9 } else { 6 };
                        self.record_move(2);
                    }
                    _ => {
                        self.intent = Intent::AttackDefend; // Thrash (always 7 + 5 Block)
                        self.intent_damage = 7;
                        self.intent_hits = 1;
                        self.intent_block = 5;
                        self.record_move(3);
                    }
                }
            }
            "LouseNormal" => {
                let mk = {
                    let num = rng.next_u32() % 100;
                    if num < 25 {
                        let forbid_grow = if a >= 17 { self.last_move(4) } else { self.last_two_moves(4) };
                        if forbid_grow { 3 } else { 4 }
                    } else if self.last_two_moves(3) {
                        4
                    } else {
                        3
                    }
                };
                match mk {
                    3 => {
                        self.intent = Intent::Attack; // Bite (5..7 A0-1, 6..8 A2+)
                        self.intent_damage = if self.rolled_damage > 0 {
                            self.rolled_damage
                        } else if a >= 2 {
                            7
                        } else {
                            6
                        };
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                    _ => {
                        self.intent = Intent::Buff; // Grow (+3 Str, A17+: +4 Str)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(4);
                    }
                }
            }
            "LouseDefensive" => {
                let mk = {
                    let num = rng.next_u32() % 100;
                    if num < 25 {
                        let forbid_web = if a >= 17 { self.last_move(4) } else { self.last_two_moves(4) };
                        if forbid_web { 3 } else { 4 }
                    } else if self.last_two_moves(3) {
                        4
                    } else {
                        3
                    }
                };
                match mk {
                    3 => {
                        self.intent = Intent::Attack; // Bite (5..7 A0-1, 6..8 A2+)
                        self.intent_damage = if self.rolled_damage > 0 {
                            self.rolled_damage
                        } else if a >= 2 {
                            7
                        } else {
                            6
                        };
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                    _ => {
                        self.intent = Intent::Debuff; // Spit Web (Weak 2)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(4);
                    }
                }
            }
            "FungiBeast" => {
                let mk = {
                    let num = rng.next_u32() % 100;
                    if num < 60 {
                        if self.last_two_moves(1) { 2 } else { 1 }
                    } else if self.last_move(2) {
                        1
                    } else {
                        2
                    }
                };
                match mk {
                    1 => {
                        self.intent = Intent::Attack; // Bite (always 6)
                        self.intent_damage = 6;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    _ => {
                        self.intent = Intent::Buff; // Grow (+3/4/5 Str)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                }
            }
            "AcidSlime_S" => {
                let mk = if self.last_move == 1 {
                    2
                } else if self.last_move == 2 {
                    1
                } else if a >= 17 {
                    2 // AcidSlime_S A17+: lastTwoMoves(1) is false on Turn 0 -> always Lick
                } else if rng.next_u32() % 2 == 0 {
                    1
                } else {
                    2
                };
                match mk {
                    1 => {
                        self.intent = Intent::Attack; // Tackle (3, A2+: 4)
                        self.intent_damage = if a >= 2 { 4 } else { 3 };
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.intent_slimed = 0;
                        self.record_move(1);
                    }
                    _ => {
                        self.intent = Intent::Debuff; // Lick (Weak 1)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.intent_slimed = 0;
                        self.record_move(2);
                    }
                }
            }
            "AcidSlime_M" => {
                let num = rng.next_u32() % 100;
                let mk = if a >= 17 {
                    if num < 40 {
                        if self.last_two_moves(1) {
                            if rng.next_u32() % 2 == 0 { 2 } else { 4 }
                        } else {
                            1
                        }
                    } else if num < 80 {
                        if self.last_two_moves(2) {
                            if rng.next_u32() % 2 == 0 { 1 } else { 4 }
                        } else {
                            2
                        }
                    } else if self.last_move(4) {
                        if rng.next_u32() % 100 < 40 { 1 } else { 2 }
                    } else {
                        4
                    }
                } else if num < 30 {
                    if self.last_two_moves(1) {
                        if rng.next_u32() % 2 == 0 { 2 } else { 4 }
                    } else {
                        1
                    }
                } else if num < 70 {
                    if self.last_move(2) {
                        if rng.next_u32() % 100 < 40 { 1 } else { 4 }
                    } else {
                        2
                    }
                } else if self.last_two_moves(4) {
                    if rng.next_u32() % 100 < 40 { 1 } else { 2 }
                } else {
                    4
                };
                let spit_dmg = if a >= 2 { 8 } else { 7 };
                let tackle_dmg = if a >= 2 { 12 } else { 10 };
                acid_slime_ml_intent(self, mk, spit_dmg, 1, tackle_dmg);
            }
            "AcidSlime_L" => {
                let num = rng.next_u32() % 100;
                let mk = if a >= 17 {
                    if num < 40 {
                        if self.last_two_moves(1) {
                            if rng.next_u32() % 100 < 60 { 2 } else { 4 }
                        } else {
                            1
                        }
                    } else if num < 70 {
                        if self.last_two_moves(2) {
                            if rng.next_u32() % 100 < 60 { 1 } else { 4 }
                        } else {
                            2
                        }
                    } else if self.last_move(4) {
                        if rng.next_u32() % 100 < 40 { 1 } else { 2 }
                    } else {
                        4
                    }
                } else if num < 30 {
                    if self.last_two_moves(1) {
                        if rng.next_u32() % 2 == 0 { 2 } else { 4 }
                    } else {
                        1
                    }
                } else if num < 70 {
                    if self.last_move(2) {
                        if rng.next_u32() % 100 < 40 { 1 } else { 4 }
                    } else {
                        2
                    }
                } else if self.last_two_moves(4) {
                    if rng.next_u32() % 100 < 40 { 1 } else { 2 }
                } else {
                    4
                };
                let spit_dmg = if a >= 2 { 12 } else { 11 };
                let tackle_dmg = if a >= 2 { 18 } else { 16 };
                acid_slime_ml_intent(self, mk, spit_dmg, 2, tackle_dmg);
            }
            "SpikeSlime_S" => {
                self.intent = Intent::Attack; // Tackle (5, A2+: 6)
                self.intent_damage = if a >= 2 { 6 } else { 5 };
                self.intent_hits = 1;
                self.intent_block = 0;
                self.intent_slimed = 0;
                self.record_move(1);
            }
            "SpikeSlime_M" => spike_slime_ml_intent(self, rng, if a >= 2 { 10 } else { 8 }, 1),
            "SpikeSlime_L" => spike_slime_ml_intent(self, rng, if a >= 2 { 18 } else { 16 }, 2),
            "Looter" => {
                let mug_dmg = if a >= 2 { 11 } else { 10 };
                let lunge_dmg = if a >= 2 { 14 } else { 12 };
                if self.charge_count == 0 {
                    self.intent = Intent::Attack; // Mug
                    self.intent_damage = mug_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                    self.charge_count = 1;
                } else if self.charge_count == 1 {
                    self.intent = Intent::Attack; // Mug
                    self.intent_damage = mug_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                    self.charge_count = 2;
                } else if self.charge_count == 2 {
                    if rng.next_u32() % 2 == 0 {
                        self.intent = Intent::Defend; // Smoke Bomb: 0 dmg + 6 Block
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 6;
                        self.record_move(2);
                        self.charge_count = 3;
                    } else {
                        self.intent = Intent::Attack; // Lunge
                        self.intent_damage = lunge_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(4);
                        self.charge_count = 4;
                    }
                } else if self.charge_count == 4 {
                    self.intent = Intent::Defend; // Smoke Bomb: 0 dmg + 6 Block
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 6;
                    self.record_move(2);
                    self.charge_count = 3;
                } else {
                    self.intent = Intent::Unknown;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(3);
                }
            }
            "Mugger" => {
                let swipe_dmg = if a >= 2 { 11 } else { 10 };
                let big_swipe_dmg = if a >= 2 { 18 } else { 16 };
                let smoke_blk = if a >= 17 { 17 } else { 11 };
                if self.charge_count == 0 {
                    self.intent = Intent::Attack; // Mug
                    self.intent_damage = swipe_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                    self.charge_count = 1;
                } else if self.charge_count == 1 {
                    self.intent = Intent::Attack; // Mug
                    self.intent_damage = swipe_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                    self.charge_count = 2;
                } else if self.charge_count == 2 {
                    if rng.next_u32() % 2 == 0 {
                        self.intent = Intent::Defend; // Smoke Bomb
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = smoke_blk;
                        self.record_move(2);
                        self.charge_count = 3;
                    } else {
                        self.intent = Intent::Attack; // Big Swipe
                        self.intent_damage = big_swipe_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(4);
                        self.charge_count = 4;
                    }
                } else if self.charge_count == 4 {
                    self.intent = Intent::Defend; // Smoke Bomb
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = smoke_blk;
                    self.record_move(2);
                    self.charge_count = 3;
                } else {
                    self.intent = Intent::Unknown;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(3);
                }
            }
            "GremlinWarrior" => {
                self.intent = Intent::Attack; // Scratch (4, A2+: 5)
                self.intent_damage = if a >= 2 { 5 } else { 4 };
                self.intent_hits = 1;
                self.intent_block = 0;
            }
            "GremlinThief" => {
                self.intent = Intent::Attack; // Puncture (9, A2+: 10)
                self.intent_damage = if a >= 2 { 10 } else { 9 };
                self.intent_hits = 1;
                self.intent_block = 0;
            }
            "GremlinFat" => {
                self.intent = Intent::AttackDebuff; // Smash/Blunt (4, A2+: 5 + Weak 1 [+ Frail 1 at A17+])
                self.intent_damage = if a >= 2 { 5 } else { 4 };
                self.intent_hits = 1;
                self.intent_block = 0;
            }
            "GremlinTsundere" => {
                let shield_blk = if a >= 17 { 11 } else if a >= 7 { 8 } else { 7 };
                if self.num_alive_minions > 1 {
                    self.intent = Intent::Defend; // Protect (7/8/11 Block to 1 random other ally)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = shield_blk;
                    self.record_move(1);
                } else {
                    self.intent = Intent::Attack; // Shield Bash (6, A2+: 8)
                    self.intent_damage = if a >= 2 { 8 } else { 6 };
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(2);
                }
            }
            "GremlinWizard" => {
                // At A17+, Ultimate Blast does NOT reset currentCharge; it fires 30 every turn forever.
                if self.move_idx == 1 {
                    if a < 17 {
                        self.charge_count = 0;
                    }
                } else if self.move_idx == 2 {
                    self.charge_count += 1;
                }
                if self.charge_count >= 3 {
                    self.intent = Intent::Attack; // Ultimate Blast (25, A2+: 30)
                    self.intent_damage = if a >= 2 { 30 } else { 25 };
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                } else {
                    self.intent = Intent::Unknown; // Charging
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(2);
                }
            }
            "SlaverRed" => {
                let stab_dmg = if a >= 2 { 14 } else { 13 };
                let scrape_dmg = if a >= 2 { 9 } else { 8 };
                let mk = if self.turn == 0 && self.last_move == 255 {
                    1 // firstTurn -> Stab
                } else {
                    let num = rng.next_u32() % 100;
                    if num >= 75 && !self.used_entangle {
                        2 // Entangle
                    } else if num >= 55 && self.used_entangle && !self.last_two_moves(1) {
                        1 // Stab
                    } else {
                        let forbid_scrape = if a >= 17 { self.last_move(3) } else { self.last_two_moves(3) };
                        if !forbid_scrape { 3 } else { 1 }
                    }
                };
                match mk {
                    2 => {
                        self.intent = Intent::Debuff; // Entangle (STRONG_DEBUFF)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.used_entangle = true;
                        self.record_move(2);
                    }
                    3 => {
                        self.intent = Intent::AttackDebuff; // Scrape (8/9 + Vuln 1/2)
                        self.intent_damage = scrape_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                    _ => {
                        self.intent = Intent::Attack; // Stab (13/14)
                        self.intent_damage = stab_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                }
            }
            "SlaverBlue" => {
                let stab_dmg = if a >= 2 { 13 } else { 12 };
                let rake_dmg = if a >= 2 { 8 } else { 7 };
                let mk = {
                    let num = rng.next_u32() % 100;
                    let forbid_rake = if a >= 17 { self.last_move(4) } else { self.last_two_moves(4) };
                    if num >= 40 && !self.last_two_moves(1) {
                        1
                    } else if !forbid_rake {
                        4
                    } else {
                        1
                    }
                };
                match mk {
                    1 => {
                        self.intent = Intent::Attack; // Stab
                        self.intent_damage = stab_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    _ => {
                        self.intent = Intent::AttackDebuff; // Rake (+ Weak 1, A17+: Weak 2)
                        self.intent_damage = rake_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(4);
                    }
                }
            }
            "GremlinNob" => {
                if self.turn == 0 {
                    self.record_move(3);
                    self.intent = Intent::Buff; // Bellow (grants Enrage 2, A18+: 3)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                } else {
                    let mk = if a >= 18 {
                        if !self.last_move(2) && !self.last_move_before(2) {
                            2
                        } else if self.last_two_moves(1) {
                            2
                        } else {
                            1
                        }
                    } else if rng.next_u32() % 100 < 33 || self.last_two_moves(1) {
                        2
                    } else {
                        1
                    };
                    if mk == 2 {
                        self.record_move(2);
                        self.intent = Intent::AttackDebuff; // Skull Bash (6/8 + Vuln 2)
                        self.intent_damage = if a >= 3 { 8 } else { 6 };
                        self.intent_hits = 1;
                        self.intent_block = 0;
                    } else {
                        self.record_move(1);
                        self.intent = Intent::Attack; // Bull Rush (14/16)
                        self.intent_damage = if a >= 3 { 16 } else { 14 };
                        self.intent_hits = 1;
                        self.intent_block = 0;
                    }
                }
            }
            "Lagavulin" => {
                let atk_dmg = if a >= 3 { 20 } else { 18 };
                if self.move_idx == 0 {
                    if self.turn < 3 {
                        self.intent = Intent::Sleep;
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.push_move_history(5);
                    } else {
                        self.move_idx = 1;
                        self.metallicize = 0;
                        self.intent = Intent::Attack;
                        self.intent_damage = atk_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.hex_orb_count = 1;
                        self.push_move_history(3);
                    }
                } else if self.hex_orb_count < 2 {
                    self.intent = Intent::Attack;
                    self.intent_damage = atk_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.hex_orb_count += 1;
                    self.push_move_history(3);
                } else {
                    self.intent = Intent::Debuff; // Siphon Soul (-1/-2 Str, -1/-2 Dex)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.hex_orb_count = 0;
                    self.push_move_history(1);
                }
            }
            "Sentry_Left" | "Sentry_Right" | "Sentries" => {
                let beam_dmg = if a >= 3 { 10 } else { 9 };
                if self.turn % 2 == 0 {
                    self.intent = Intent::Debuff; // Bolt (2/3 Dazed)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                } else {
                    self.intent = Intent::Attack; // Beam (9/10)
                    self.intent_damage = beam_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                }
            }
            "Sentry_Mid" => {
                let beam_dmg = if a >= 3 { 10 } else { 9 };
                if self.turn % 2 == 0 {
                    self.intent = Intent::Attack; // Beam (9/10)
                    self.intent_damage = beam_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                } else {
                    self.intent = Intent::Debuff; // Bolt (2/3 Dazed)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                }
            }
            "TheGuardian" => {
                let bash_dmg = if a >= 4 { 36 } else { 32 };
                let roll_dmg = if a >= 4 { 10 } else { 9 };
                if self.move_idx == 2 {
                    match self.hex_orb_count {
                        0 => {
                            self.intent = Intent::Attack; // Roll Attack (9/10)
                            self.intent_damage = roll_dmg;
                            self.intent_hits = 1;
                            self.intent_block = 0;
                            self.hex_orb_count = 1;
                            self.push_move_history(3);
                        }
                        _ => {
                            self.intent = Intent::AttackBuff; // Twin Slam (always 8x2) -> reopen
                            self.intent_damage = 8;
                            self.intent_hits = 2;
                            self.intent_block = 0;
                            self.hex_orb_count = 2;
                            self.push_move_history(4);
                        }
                    }
                } else {
                    match self.hex_orb_count {
                        0 => {
                            self.intent = Intent::Defend; // Charge Up (+9 Block)
                            self.intent_block = 9;
                            self.intent_damage = 0;
                            self.intent_hits = 0;
                            self.hex_orb_count = 1;
                            self.push_move_history(6);
                        }
                        1 => {
                            self.intent = Intent::Attack; // Fierce Bash (32/36)
                            self.intent_damage = bash_dmg;
                            self.intent_hits = 1;
                            self.intent_block = 0;
                            self.hex_orb_count = 2;
                            self.push_move_history(2);
                        }
                        2 => {
                            self.intent = Intent::Debuff; // Vent Steam (Weak 2 + Vuln 2)
                            self.intent_damage = 0;
                            self.intent_hits = 0;
                            self.intent_block = 0;
                            self.hex_orb_count = 3;
                            self.push_move_history(7);
                        }
                        _ => {
                            self.intent = Intent::Attack; // Whirlwind (always 5x4)
                            self.intent_damage = 5;
                            self.intent_hits = 4;
                            self.intent_block = 0;
                            self.hex_orb_count = 0;
                            self.push_move_history(5);
                        }
                    }
                }
            }
            "SlimeBoss" => {
                match self.turn % 3 {
                    0 => {
                        self.intent = Intent::Debuff; // Goop Spray (3 Slimed, A19+: 5)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(4);
                    }
                    1 => {
                        self.intent = Intent::Unknown; // Preparing
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                    _ => {
                        self.intent = Intent::Attack; // Slam (35, A4+: 38)
                        self.intent_damage = if a >= 4 { 38 } else { 35 };
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                }
            }
            "Hexaghost" => {
                if self.turn == 0 {
                    self.intent = Intent::Unknown; // Activate
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.move_idx = 5;
                } else if self.turn == 1 {
                    self.intent = Intent::Attack; // Divider (always (hp/12 + 1) x 6)
                    self.intent_damage = player_hp / 12 + 1;
                    self.intent_hits = 6;
                    self.intent_block = 0;
                    self.move_idx = 1;
                } else {
                    match self.hex_orb_count {
                        0 | 2 | 5 => {
                            self.intent = Intent::AttackDebuff; // Sear (always 6 + 1/2 Burn/Burn+)
                            self.intent_damage = 6;
                            self.intent_hits = 1;
                            self.intent_block = 0;
                            self.move_idx = 4;
                        }
                        1 | 4 => {
                            self.intent = Intent::Attack; // Fire Tackle (5x2, A4+: 6x2)
                            self.intent_damage = if a >= 4 { 6 } else { 5 };
                            self.intent_hits = 2;
                            self.intent_block = 0;
                            self.move_idx = 2;
                        }
                        3 => {
                            self.intent = Intent::Buff; // Strengthen (Java DEFEND_BUFF -> +12 Block + 2/3 Str)
                            self.intent_damage = 0;
                            self.intent_hits = 0;
                            self.intent_block = 12;
                            self.move_idx = 3;
                        }
                        _ => {
                            self.intent = Intent::AttackDebuff; // Inferno (2x6, A4+: 3x6 + Burn+ upgrade)
                            self.intent_damage = if a >= 4 { 3 } else { 2 };
                            self.intent_hits = 6;
                            self.intent_block = 0;
                            self.move_idx = 6;
                        }
                    }
                    self.hex_orb_count = (self.hex_orb_count + 1) % 7;
                }
            }

            // ==================== ACT 2 ====================
            "BanditPointy" | "BanditChild" => {
                self.record_move(1);
                self.intent = Intent::Attack;
                self.intent_damage = if a >= 2 { 6 } else { 5 };
                self.intent_hits = 2;
                self.intent_block = 0;
            }
            "BanditLeader" => {
                if self.turn == 0 {
                    self.record_move(2);
                    self.intent = Intent::Unknown;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                } else if a >= 17 && self.last_move == 1 && !self.last_two_moves(1) {
                    self.record_move(1);
                    self.intent = Intent::Attack; // A17+ Cross Slash repeats twice: 2->3->1->1->3
                    self.intent_damage = 17;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                } else if self.last_move == 2 || self.last_move == 1 {
                    self.record_move(3);
                    self.intent = Intent::AttackDebuff; // Agonizing Slash (10/12 + 2/3 Weak)
                    self.intent_damage = if a >= 2 { 12 } else { 10 };
                    self.intent_hits = 1;
                    self.intent_block = 0;
                } else {
                    self.record_move(1);
                    self.intent = Intent::Attack; // Cross Slash (15/17)
                    self.intent_damage = if a >= 2 { 17 } else { 15 };
                    self.intent_hits = 1;
                    self.intent_block = 0;
                }
            }
            "BanditBear" => {
                if self.turn == 0 {
                    self.record_move(2);
                    self.intent = Intent::Debuff; // Bear Hug (-2/-4 Dex)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                } else if self.last_move == 2 || self.last_move == 1 {
                    self.record_move(3);
                    self.intent = Intent::AttackDefend; // Lunge (9/10 + 9 Block)
                    self.intent_damage = if a >= 2 { 10 } else { 9 };
                    self.intent_hits = 1;
                    self.intent_block = 9;
                } else {
                    self.record_move(1);
                    self.intent = Intent::Attack; // Maul (18/20)
                    self.intent_damage = if a >= 2 { 20 } else { 18 };
                    self.intent_hits = 1;
                    self.intent_block = 0;
                }
            }
            "Byrd" => {
                let default_flight = if a >= 17 { 4 } else { 3 };
                if self.flight > 0 {
                    self.flight = if self.flight_max > 0 { self.flight_max } else { default_flight };
                }

                if self.move_idx == 4 {
                    self.intent = Intent::Attack; // Headbutt (always 3)
                    self.intent_damage = 3;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.move_idx = 5;
                    self.last_move = 5;
                } else if self.move_idx == 5 {
                    self.intent = Intent::Unknown; // Go Airborne (Intent.UNKNOWN in STS)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.move_idx = 2;
                    self.last_move = 2;
                } else {
                    if self.move_idx == 2 {
                        self.flight = if self.flight_max > 0 { self.flight_max } else { default_flight };
                        self.move_idx = 0;
                    }
                    if self.flight > 0 {
                        self.flight = if self.flight_max > 0 { self.flight_max } else { default_flight };
                    }
                    let peck_hits = if a >= 2 { 6 } else { 5 };
                    let swoop_dmg = if a >= 2 { 14 } else { 12 };
                    let num = rng.next_u32() % 100;
                    let mk = if self.last_move == 255 {
                        if (rng.next_u32() % 1000) < 375 { 6 } else { 1 }
                    } else if num < 50 {
                        if self.last_two_moves(1) {
                            if (rng.next_u32() % 100) < 40 { 3 } else { 6 }
                        } else {
                            1
                        }
                    } else if num < 70 {
                        if self.last_move(3) {
                            if (rng.next_u32() % 1000) < 375 { 6 } else { 1 }
                        } else {
                            3
                        }
                    } else if self.last_move(6) {
                        if (rng.next_u32() % 10000) < 2857 { 3 } else { 1 }
                    } else {
                        6
                    };
                    match mk {
                        1 => {
                            self.intent = Intent::Attack; // Peck (1x5, A2+: 1x6)
                            self.intent_damage = 1;
                            self.intent_hits = peck_hits;
                            self.intent_block = 0;
                            self.record_move(1);
                        }
                        3 => {
                            self.intent = Intent::Attack; // Swoop (12, A2+: 14)
                            self.intent_damage = swoop_dmg;
                            self.intent_hits = 1;
                            self.intent_block = 0;
                            self.record_move(3);
                        }
                        _ => {
                            self.intent = Intent::Buff; // Caw (+1 Str)
                            self.intent_damage = 0;
                            self.intent_hits = 0;
                            self.intent_block = 0;
                            self.record_move(6);
                        }
                    }
                }
            }
            "Chosen" => {
                let poke_dmg = if a >= 2 { 6 } else { 5 };
                let zap_dmg = if a >= 2 { 21 } else { 18 };
                let debil_dmg = if a >= 2 { 12 } else { 10 };
                if self.turn == 0 && a >= 17 {
                    self.intent = Intent::Debuff; // A17+: Turn 0 opens Hex
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(4);
                } else if self.turn == 0 {
                    self.intent = Intent::Attack; // Poke (5x2, A2+: 6x2)
                    self.intent_damage = poke_dmg;
                    self.intent_hits = 2;
                    self.intent_block = 0;
                    self.record_move(5);
                } else if self.turn == 1 && a < 17 {
                    self.intent = Intent::Debuff; // Hex
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(4);
                } else {
                    let num = rng.next_u32() % 100;
                    if !self.last_move(3) && !self.last_move(2) {
                        if num < 50 {
                            self.intent = Intent::AttackDebuff; // Debilitate (10/12 + Vuln 2)
                            self.intent_damage = debil_dmg;
                            self.intent_hits = 1;
                            self.intent_block = 0;
                            self.record_move(3);
                        } else {
                            self.intent = Intent::Debuff; // Drain (Weak 3 + self Str 3)
                            self.intent_damage = 0;
                            self.intent_hits = 0;
                            self.intent_block = 0;
                            self.record_move(2);
                        }
                    } else if num < 40 {
                        self.intent = Intent::Attack; // Zap (18/21)
                        self.intent_damage = zap_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    } else {
                        self.intent = Intent::Attack; // Poke (5x2 / 6x2)
                        self.intent_damage = poke_dmg;
                        self.intent_hits = 2;
                        self.intent_block = 0;
                        self.record_move(5);
                    }
                }
            }
            "Shelled Parasite" | "ShelledParasite" => {
                let double_dmg = if a >= 2 { 7 } else { 6 };
                let fell_dmg = if a >= 2 { 21 } else { 18 };
                let suck_dmg = if a >= 2 { 12 } else { 10 };
                // Post-Stun STS bytecode pushes FELL (1) to moveHistory then runs RollMoveAction.
                if self.move_idx == 4 {
                    self.record_move(1);
                }
                let mk = if self.move_idx != 1 && self.turn == 0 {
                    if a >= 17 {
                        1 // A17+ always opens Fell
                    } else if rng.next_u32() % 2 == 0 {
                        2
                    } else {
                        3
                    }
                } else {
                    let num = rng.next_u32() % 100;
                    if num < 20 {
                        if !self.last_move(1) {
                            1
                        } else {
                            let r2 = 20 + (rng.next_u32() % 80);
                            if r2 < 60 {
                                if !self.last_two_moves(2) { 2 } else { 3 }
                            } else if !self.last_two_moves(3) {
                                3
                            } else {
                                2
                            }
                        }
                    } else if num < 60 {
                        if !self.last_two_moves(2) { 2 } else { 3 }
                    } else if !self.last_two_moves(3) {
                        3
                    } else {
                        2
                    }
                };
                match mk {
                    1 => {
                        self.intent = Intent::AttackDebuff; // Fell (18/21 + Frail 2)
                        self.intent_damage = fell_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    2 => {
                        self.intent = Intent::Attack; // Double Strike (6x2 / 7x2)
                        self.intent_damage = double_dmg;
                        self.intent_hits = 2;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                    _ => {
                        self.intent = Intent::AttackBuff; // Life Suck (10/12)
                        self.intent_damage = suck_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                }
            }
            "SphericGuardian" => {
                let atk_dmg = if a >= 2 { 11 } else { 10 };
                if self.turn == 0 {
                    self.intent = Intent::Defend; // Activate (+25 Block, A17+: +35)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = if a >= 17 { 35 } else { 25 };
                    self.record_move(2);
                } else if self.turn == 1 {
                    self.intent = Intent::AttackDebuff; // Frail Attack (10/11 + 5 Frail)
                    self.intent_damage = atk_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(4);
                } else if self.last_move(1) {
                    self.intent = Intent::AttackDefend; // Harden (10/11 + 15 Block)
                    self.intent_damage = atk_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 15;
                    self.record_move(3);
                } else {
                    self.intent = Intent::Attack; // Slam (10x2 / 11x2)
                    self.intent_damage = atk_dmg;
                    self.intent_hits = 2;
                    self.intent_block = 0;
                    self.record_move(1);
                }
            }
            "SnakePlant" => {
                let chomp_dmg = if a >= 2 { 8 } else { 7 };
                let num = rng.next_u32() % 100;
                let spores_cd = if a >= 17 {
                    self.last_move(2) || self.last_move_before(2)
                } else {
                    self.last_move(2)
                };
                if num < 65 {
                    if self.last_two_moves(1) {
                        self.intent = Intent::Debuff; // Enfeebling Spores
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(2);
                    } else {
                        self.intent = Intent::Attack; // Chompy Chomps (7x3 / 8x3)
                        self.intent_damage = chomp_dmg;
                        self.intent_hits = 3;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                } else if spores_cd {
                    self.intent = Intent::Attack;
                    self.intent_damage = chomp_dmg;
                    self.intent_hits = 3;
                    self.intent_block = 0;
                    self.record_move(1);
                } else {
                    self.intent = Intent::Debuff;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(2);
                }
            }
            "Snecko" => {
                let tail_dmg = if a >= 2 { 10 } else { 8 };
                let bite_dmg = if a >= 2 { 18 } else { 15 };
                if self.turn == 0 {
                    self.intent = Intent::Debuff; // Perplexing Glare (Confused)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(1);
                } else {
                    let num = rng.next_u32() % 100;
                    if num < 40 || self.last_two_moves(2) {
                        self.intent = Intent::AttackDebuff; // Tail Whip (8/10 + debuffs)
                        self.intent_damage = tail_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    } else {
                        self.intent = Intent::Attack; // Bite (15/18)
                        self.intent_damage = bite_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                }
            }
            "Centurion" => {
                let protect_blk = if a >= 17 { 20 } else { 15 };
                let slash_dmg = if a >= 2 { 14 } else { 12 };
                let fury_dmg = if a >= 2 { 7 } else { 6 };
                let num = rng.next_u32() % 100;
                let alive_count = self.num_alive_minions;
                if num >= 65 && !self.last_two_moves(2) && !self.last_two_moves(3) {
                    if alive_count > 1 {
                        self.intent = Intent::Defend;
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = protect_blk;
                        self.record_move(2);
                    } else {
                        self.intent = Intent::Attack; // Fury (6x3 / 7x3)
                        self.intent_damage = fury_dmg;
                        self.intent_hits = 3;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                } else if !self.last_two_moves(1) {
                    self.intent = Intent::Attack; // Slash (12/14)
                    self.intent_damage = slash_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                } else if alive_count > 1 {
                    self.intent = Intent::Defend;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = protect_blk;
                    self.record_move(2);
                } else {
                    self.intent = Intent::Attack;
                    self.intent_damage = fury_dmg;
                    self.intent_hits = 3;
                    self.intent_block = 0;
                    self.record_move(3);
                }
            }
            "Healer" | "Mystic" => {
                let heal_threshold = if a >= 17 { 20 } else { 15 };
                let atk_dmg = if a >= 2 { 9 } else { 8 };
                if self.missing_ally_hp > heal_threshold && !self.last_two_moves(2) {
                    self.intent = Intent::Buff; // Heal (16, A17+: 20 to all alive monsters)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(2);
                } else {
                    let num = rng.next_u32() % 100;
                    let forbid_atk = if a >= 17 { self.last_move(1) } else { self.last_two_moves(1) };
                    if num >= 40 && !forbid_atk {
                        self.intent = Intent::AttackDebuff; // Attack (8/9 + Frail 2)
                        self.intent_damage = atk_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    } else if !self.last_two_moves(3) {
                        self.intent = Intent::Buff; // Buff (+2/3/4 Str to all alive monsters)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(3);
                    } else {
                        self.intent = Intent::AttackDebuff;
                        self.intent_damage = atk_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                }
            }
            "BookOfStabbing" => {
                let multi_dmg = if a >= 3 { 7 } else { 6 };
                let big_dmg = if a >= 3 { 24 } else { 21 };
                let num = rng.next_u32() % 100;
                if num < 15 {
                    if self.last_move(2) {
                        self.hex_orb_count += 1;
                        self.intent = Intent::Attack;
                        self.intent_damage = multi_dmg;
                        self.intent_hits = self.hex_orb_count;
                        self.intent_block = 0;
                        self.record_move(1);
                    } else {
                        if a >= 18 {
                            self.hex_orb_count += 1;
                        }
                        self.intent = Intent::Attack; // Big Stab (21, A3+: 24)
                        self.intent_damage = big_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                } else if self.last_two_moves(1) {
                    if a >= 18 {
                        self.hex_orb_count += 1;
                    }
                    self.intent = Intent::Attack; // Big Stab (21, A3+: 24)
                    self.intent_damage = big_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(2);
                } else {
                    self.hex_orb_count += 1;
                    self.intent = Intent::Attack;
                    self.intent_damage = multi_dmg;
                    self.intent_hits = self.hex_orb_count;
                    self.intent_block = 0;
                    self.record_move(1);
                }
            }
            "GremlinLeader" => {
                let minions = self.num_alive_minions();
                let roll = rng.next_u32() % 100;
                let enc_blk = if a >= 18 { 10 } else { 6 };

                let last_was_summon = self.last_move(10) || self.last_move(2);
                let last_was_encourage = self.last_move(3);
                let last_was_stab = self.last_move(1) || self.last_move(4);

                let set_summon = |m: &mut Self| {
                    m.intent = Intent::Unknown;
                    m.intent_damage = 0;
                    m.intent_hits = 0;
                    m.intent_block = 0;
                    m.record_move(10);
                };
                let set_encourage = |m: &mut Self| {
                    m.intent = Intent::Buff; // Encourage (+3/4/5 Str all, +6/10 Block minions)
                    m.intent_damage = 0;
                    m.intent_hits = 0;
                    m.intent_block = enc_blk;
                    m.record_move(3);
                };
                let set_stab = |m: &mut Self| {
                    m.intent = Intent::Attack; // Stab (always 6x3 across A0-A20)
                    m.intent_damage = 6;
                    m.intent_hits = 3;
                    m.intent_block = 0;
                    m.record_move(1);
                };

                if minions == 0 {
                    if roll < 75 {
                        if !last_was_summon { set_summon(self); } else { set_stab(self); }
                    } else if !last_was_stab {
                        set_stab(self);
                    } else {
                        set_summon(self);
                    }
                } else if minions == 1 {
                    if roll < 50 {
                        if !last_was_summon {
                            set_summon(self);
                        } else {
                            let roll2 = 50 + rng.next_u32() % 50;
                            if roll2 < 80 {
                                if !last_was_encourage { set_encourage(self); } else { set_stab(self); }
                            } else if !last_was_stab {
                                set_stab(self);
                            } else {
                                set_encourage(self);
                            }
                        }
                    } else if roll < 80 {
                        if !last_was_encourage { set_encourage(self); } else { set_stab(self); }
                    } else if !last_was_stab {
                        set_stab(self);
                    } else {
                        let roll2 = rng.next_u32() % 81;
                        if roll2 < 50 {
                            if !last_was_summon { set_summon(self); } else { set_encourage(self); }
                        } else if !last_was_encourage {
                            set_encourage(self);
                        } else {
                            set_summon(self);
                        }
                    }
                } else if roll < 66 {
                    if !last_was_encourage { set_encourage(self); } else { set_stab(self); }
                } else if !last_was_stab {
                    set_stab(self);
                } else {
                    set_encourage(self);
                }
            }
            "Taskmaster" | "SlaverBoss" => {
                // Scouring Whip deals constant 7 dmg across A0-A20 (+1/2/3 Wounds, A18+: +1 Str)
                self.intent = Intent::AttackDebuff;
                self.intent_damage = 7;
                self.intent_hits = 1;
                self.intent_block = 0;
                self.record_move(2);
            }
            "Champ" => {
                let num = rng.next_u32() % 100;
                let last = self.last_move;
                let last_before = self.second_last_move;
                let slash_dmg = if a >= 4 { 18 } else { 16 };
                let slap_dmg = if a >= 4 { 14 } else { 12 };
                let forge_block = if a >= 19 {
                    20
                } else if a >= 9 {
                    18
                } else {
                    CHAMP_FORGE_BLOCK
                };
                let def_roll_cap = if a >= 19 { 30 } else { 15 };
                self.num_turns += 1;

                if (self.current_hp as f32) < (self.max_hp as f32) / 2.0 && !self.phase2 {
                    self.trigger_champ_limit_break();
                    return;
                }
                if self.phase2 && last != CHAMP_EXECUTE && last_before != CHAMP_EXECUTE {
                    self.record_move(CHAMP_EXECUTE);
                    self.intent = Intent::Attack;
                    self.intent_damage = 10;
                    self.intent_hits = 2;
                    self.intent_block = 0;
                    return;
                }
                if !self.phase2 && self.num_turns == CHAMP_TAUNT_TURN {
                    self.num_turns = 0;
                    self.record_move(CHAMP_TAUNT);
                    self.intent = Intent::Debuff;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    return;
                }
                if last != CHAMP_DEFENSIVE_STANCE && self.forge_count < self.forge_threshold && num <= def_roll_cap {
                    self.forge_count += 1;
                    self.record_move(CHAMP_DEFENSIVE_STANCE);
                    self.intent = Intent::Buff;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = forge_block;
                    return;
                }
                if last != CHAMP_GLOAT && last != CHAMP_DEFENSIVE_STANCE && num <= 30 {
                    self.record_move(CHAMP_GLOAT);
                    self.intent = Intent::Buff;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    return;
                }
                if last != CHAMP_FACE_SLAP && num <= 55 {
                    self.record_move(CHAMP_FACE_SLAP);
                    self.intent = Intent::AttackDebuff;
                    self.intent_damage = slap_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    return;
                }
                if last != CHAMP_HEAVY_SLASH {
                    self.record_move(CHAMP_HEAVY_SLASH);
                    self.intent = Intent::Attack;
                    self.intent_damage = slash_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                } else {
                    self.record_move(CHAMP_FACE_SLAP);
                    self.intent = Intent::AttackDebuff;
                    self.intent_damage = slap_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                }
            }
            "BronzeAutomaton" | "Bronze Automaton" | "Automaton" => {
                let flail_dmg = if a >= 4 { 8 } else { AUTO_FLAIL_DMG };
                let beam_dmg = if a >= 4 { 50 } else { AUTO_BEAM_DMG };
                let boost_block = if a >= 9 { 12 } else { AUTO_BOOST_BLOCK };
                if self.turn == 0 {
                    self.num_turns = 0;
                    self.record_move(AUTO_SPAWN_ORBS);
                    self.intent = Intent::Unknown;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    return;
                }
                let last = self.last_move;
                if self.num_turns == AUTO_BEAM_TURN {
                    self.num_turns = 0;
                    self.record_move(AUTO_HYPER_BEAM);
                    self.intent = Intent::Attack;
                    self.intent_damage = beam_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    return;
                }
                if last == AUTO_HYPER_BEAM {
                    if a >= 19 {
                        // A19+: Automaton uses Boost (12 Block + 4 Str) instead of Stunned,
                        // WITHOUT incrementing num_turns (BronzeAutomaton.java:181-184).
                        self.record_move(AUTO_BOOST);
                        self.intent = Intent::Buff;
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = boost_block;
                    } else {
                        self.record_move(AUTO_STUNNED);
                        self.intent = Intent::Stun;
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                    }
                    return;
                }
                if last == AUTO_STUNNED || last == AUTO_BOOST || last == AUTO_SPAWN_ORBS {
                    self.num_turns += 1;
                    self.record_move(AUTO_FLAIL);
                    self.intent = Intent::Attack;
                    self.intent_damage = flail_dmg;
                    self.intent_hits = 2;
                    self.intent_block = 0;
                    return;
                }
                self.num_turns += 1;
                self.record_move(AUTO_BOOST);
                self.intent = Intent::Buff;
                self.intent_damage = 0;
                self.intent_hits = 0;
                self.intent_block = boost_block;
            }
            "BronzeOrb" => {
                let num = rng.next_u32() % 100;
                if !self.used_stasis && num >= 25 {
                    self.used_stasis = true;
                    self.intent = Intent::Debuff;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(AUTO_ORB_STASIS);
                } else if num >= 70 && !self.last_two_moves(AUTO_ORB_SUPPORT) {
                    self.intent = Intent::Defend;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(AUTO_ORB_SUPPORT);
                } else if !self.last_two_moves(AUTO_ORB_BEAM) {
                    self.intent = Intent::Attack; // Always 8 dmg
                    self.intent_damage = AUTO_ORB_BEAM_DMG;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(AUTO_ORB_BEAM);
                } else {
                    self.intent = Intent::Defend;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(AUTO_ORB_SUPPORT);
                }
            }
            "TheCollector" | "Collector" => {
                let fireball_dmg = if a >= 4 { 21 } else { 18 };
                let buff_block = if a >= 19 { 23 } else if a >= 9 { 18 } else { 15 };
                if self.turn == 0 {
                    self.intent = Intent::Unknown;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.move_idx = 1;
                } else if self.turn == 3 {
                    self.intent = Intent::Debuff; // You are Mine! (3/5 Weak, Vuln, Frail)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.move_idx = 4;
                } else if self.move_idx == 5 {
                    self.intent = Intent::Unknown;
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.move_idx = 55;
                } else {
                    let r = rng.next_u32() % 100;
                    let minion_dead = self.num_alive_minions < 2;
                    let last_was_revive = self.move_idx == 55 || self.last_move == 5;
                    if r <= 25 && minion_dead && !last_was_revive {
                        self.intent = Intent::Unknown; // Revive (26%)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(5);
                        self.move_idx = 5;
                    } else if r <= 70 && self.move_idx != 12 {
                        // Fireball (45% in 26..=70, max 2 consec)
                        self.intent = Intent::Attack;
                        self.intent_damage = fireball_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        let next_fb_idx = if self.move_idx == 2 { 12 } else { 2 };
                        self.record_move(2);
                        self.move_idx = next_fb_idx;
                    } else if self.move_idx != 3 {
                        // Buff (29% in 71..=99, not back-to-back)
                        self.intent = Intent::Buff;
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = buff_block;
                        self.record_move(3);
                        self.move_idx = 3;
                    } else {
                        // Fallback Fireball
                        self.intent = Intent::Attack;
                        self.intent_damage = fireball_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(2);
                        self.move_idx = 2;
                    }
                }
            }
            "TorchHead" => {
                // TorchHead.java: ATTACK_DMG = 7 across ALL ascensions A0-A20
                self.intent = Intent::Attack;
                self.intent_damage = 7;
                self.intent_hits = 1;
                self.intent_block = 0;
            }

            // ==================== ACT 3 ====================
            "Darkling" => {
                let nip_dmg = if self.rolled_damage > 0 {
                    self.rolled_damage
                } else if a >= 2 {
                    11
                } else {
                    9
                };
                let chomp_dmg = if a >= 2 { 9 } else { 8 };
                let mk = if self.turn == 0 && self.last_move == 255 {
                    if rng.next_u32() % 100 < 50 { 2 } else { 3 }
                } else {
                    let mut num = rng.next_u32() % 100;
                    let mut guard = 0;
                    loop {
                        guard += 1;
                        if guard > 32 {
                            break 3;
                        }
                        if num < 40 {
                            if !self.last_move(1) && self.slot_idx % 2 == 0 {
                                break 1;
                            }
                            num = 40 + (rng.next_u32() % 60);
                        } else if num < 70 {
                            if !self.last_move(2) {
                                break 2;
                            }
                            break 3;
                        } else if !self.last_two_moves(3) {
                            break 3;
                        } else {
                            num = rng.next_u32() % 100;
                        }
                    }
                };
                match mk {
                    1 => {
                        self.intent = Intent::Attack; // Chomp (8x2, A2+: 9x2; even slots only)
                        self.intent_damage = chomp_dmg;
                        self.intent_hits = 2;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    2 => {
                        self.intent = if a >= 17 { Intent::Buff } else { Intent::Defend }; // Harden (+12 Block, A17+: +2 Str)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 12;
                        self.record_move(2);
                    }
                    _ => {
                        self.intent = Intent::Attack; // Nip (rolled 7..11, A2+: 9..13)
                        self.intent_damage = nip_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                }
            }
            "OrbWalker" => {
                let laser_dmg = if a >= 2 { 11 } else { 10 };
                let claw_dmg = if a >= 2 { 16 } else { 15 };
                let num = rng.next_u32() % 100;
                let mk = if num < 40 {
                    if !self.last_two_moves(2) { 2 } else { 1 }
                } else if !self.last_two_moves(1) {
                    1
                } else {
                    2
                };
                match mk {
                    1 => {
                        self.intent = Intent::AttackDebuff; // Laser (10/11 + 1 Burn draw + 1 Burn discard)
                        self.intent_damage = laser_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    _ => {
                        self.intent = Intent::Attack; // Claw (15/16)
                        self.intent_damage = claw_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                }
            }
            "Spiker" => {
                let cut_dmg = if a >= 2 { 9 } else { 7 };
                if self.charge_count > 5 {
                    self.intent = Intent::Attack; // Cut
                    self.intent_damage = cut_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                } else if rng.next_u32() % 100 < 50 && self.last_move != 1 {
                    self.intent = Intent::Attack; // Cut
                    self.intent_damage = cut_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                } else {
                    self.intent = Intent::Buff; // Spike (+2 Thorns)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(2);
                }
            }
            "Exploder" => {
                if self.turn < 2 {
                    self.intent = Intent::Attack; // Slam (9, A2+: 11)
                    self.intent_damage = if a >= 2 { 11 } else { 9 };
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                } else {
                    self.intent = Intent::Unknown; // Explosive(3) fires 30 THORNS damage on turn 3
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(2);
                }
            }
            "Repulsor" => {
                let atk_dmg = if a >= 2 { 13 } else { 11 };
                if rng.next_u32() % 100 < 20 && !self.last_move(2) {
                    self.intent = Intent::Attack; // Bash (11, A2+: 13)
                    self.intent_damage = atk_dmg;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(2);
                } else {
                    self.intent = Intent::Debuff; // Repulse (2 Dazed to draw pile)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(1);
                }
            }
            "Maw" => {
                let slam_dmg = if a >= 2 { 30 } else { 25 };
                if self.turn == 0 && self.last_move == 255 {
                    self.intent = Intent::Debuff; // Roar (3 Weak + 3 Frail, A17+: 5+5)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(2);
                } else {
                    let num = rng.next_u32() % 100;
                    if num < 50 && !self.last_move(5) {
                        self.intent = Intent::Attack; // Nom (always 5 dmg * ((turn+2)/2) hits)
                        self.intent_damage = 5;
                        self.intent_hits = ((self.turn + 2) / 2).max(1);
                        self.intent_block = 0;
                        self.record_move(5);
                    } else if self.last_move(3) || self.last_move(5) {
                        self.intent = Intent::Buff; // Drool (+3 Str, A17+: +5 Str)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(4);
                    } else {
                        self.intent = Intent::Attack; // Slam (25, A2+: 30)
                        self.intent_damage = slam_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                }
            }
            "Transient" => {
                let start_dmg = if a >= 2 { 40 } else { 30 };
                self.intent = Intent::Attack;
                self.intent_damage = start_dmg + self.turn * 10;
                self.intent_hits = 1;
                self.intent_block = 0;
            }
            "Nemesis" => {
                if self.turn % 2 == 1 {
                    self.intangible = 1;
                } else {
                    self.intangible = 0;
                }
                let fire_dmg = if a >= 3 { 7 } else { 6 };
                self.charge_count -= 1;
                let mk = if self.turn == 0 {
                    if rng.next_u32() % 100 < 50 { 2 } else { 4 }
                } else {
                    let num = rng.next_u32() % 100;
                    if num < 30 {
                        if self.last_move != 3 && self.charge_count <= 0 {
                            self.charge_count = 2;
                            3
                        } else if rng.next_u32() % 2 == 0 {
                            if !self.last_two_moves(2) { 2 } else { 4 }
                        } else if self.last_move != 4 {
                            4
                        } else {
                            2
                        }
                    } else if num < 65 {
                        if !self.last_two_moves(2) {
                            2
                        } else if rng.next_u32() % 2 == 0 {
                            if self.charge_count > 0 { 4 } else { self.charge_count = 2; 3 }
                        } else {
                            4
                        }
                    } else if self.last_move != 4 {
                        4
                    } else if rng.next_u32() % 2 == 0 && self.charge_count <= 0 {
                        self.charge_count = 2;
                        3
                    } else {
                        2
                    }
                };
                match mk {
                    3 => {
                        self.intent = Intent::Attack; // Scythe (always 45 across A0-A20)
                        self.intent_damage = 45;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                    4 => {
                        self.intent = Intent::Debuff; // Tri-Burn (3, A18+: 5 Burns)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(4);
                    }
                    _ => {
                        self.intent = Intent::Attack; // Fire (6x3, A3+: 7x3)
                        self.intent_damage = fire_dmg;
                        self.intent_hits = 3;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                }
            }
            "GiantHead" => {
                let countdown = if a >= 18 { 3 } else { 4 };
                if self.turn < countdown {
                    let num = rng.next_u32() % 100;
                    if (num < 50 && !self.last_two_moves(1)) || self.last_two_moves(3) {
                        self.intent = Intent::Debuff; // Glare (Weak 1)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(1);
                    } else {
                        self.intent = Intent::Attack; // Count (always 13 across A0-A20)
                        self.intent_damage = 13;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                } else {
                    let start_dmg = if a >= 3 { 40 } else { 30 };
                    let cap_dmg = if a >= 3 { 70 } else { 60 };
                    let steps = (self.turn - countdown).max(0);
                    self.intent = Intent::Attack; // It Is Time
                    self.intent_damage = (start_dmg + steps * 5).min(cap_dmg);
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(2);
                }
            }
            "Reptomancer" => {
                let strike_dmg = if a >= 3 { 16 } else { 13 };
                let bite_dmg = if a >= 3 { 34 } else { 30 };
                let mk = if self.turn == 0 && self.last_move == 255 {
                    2 // firstMove -> SPAWN_DAGGER
                } else {
                    let mut num = rng.next_u32() % 100;
                    loop {
                        if num < 33 {
                            if self.last_move != 1 {
                                break 1;
                            }
                            num = 33 + rng.next_u32() % 67;
                        } else if num < 66 {
                            break if !self.last_two_moves(2) && self.can_spawn_dagger { 2 } else { 1 };
                        } else if self.last_move != 3 {
                            break 3;
                        } else {
                            num = rng.next_u32() % 66;
                        }
                    }
                };
                match mk {
                    1 => {
                        self.intent = Intent::AttackDebuff; // Snake Strike (13x2 / 16x2 + Weak 1)
                        self.intent_damage = strike_dmg;
                        self.intent_hits = 2;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    2 => {
                        self.intent = Intent::Unknown; // Spawn Daggers (1, A18+: 2)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                    _ => {
                        self.intent = Intent::Attack; // Big Bite (30, A3+: 34)
                        self.intent_damage = bite_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                }
            }
            "Dagger" => {
                // SnakeDagger.java: Stab 9, Explode 25 across ALL ascensions A0-A20
                if self.turn == 0 {
                    self.intent = Intent::AttackDebuff; // Stab (9 + 1 Wound)
                    self.intent_damage = 9;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(1);
                } else {
                    self.intent = Intent::Attack; // Explode (25)
                    self.intent_damage = 25;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(2);
                }
            }
            "SpireGrowth" | "Serpent" => {
                let tackle_dmg = if a >= 2 { 18 } else { 16 };
                let smash_dmg = if a >= 2 { 25 } else { 22 };
                let mk = if a >= 17 && !self.player_constricted && !self.last_move(2) {
                    2 // A17+ prioritizes Constrict whenever unconstricted & !lastMove(2)
                } else {
                    let num = rng.next_u32() % 100;
                    if num < 50 && !self.last_two_moves(1) {
                        1
                    } else if !self.player_constricted && !self.last_move(2) {
                        2
                    } else if !self.last_two_moves(3) {
                        3
                    } else {
                        1
                    }
                };
                match mk {
                    1 => {
                        self.intent = Intent::Attack; // Quick Tackle (16/18)
                        self.intent_damage = tackle_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    2 => {
                        self.intent = Intent::Debuff; // Constrict (10, A17+: 12)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                    _ => {
                        self.intent = Intent::Attack; // Smash (22/25)
                        self.intent_damage = smash_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                }
            }
            "WrithingMass" => {
                let big_dmg = if a >= 2 { 38 } else { 32 };
                let multi_dmg = if a >= 2 { 9 } else { 7 };
                let flail_val = if a >= 2 { 16 } else { 15 };
                let wither_dmg = if a >= 2 { 12 } else { 10 };
                let mk = if self.turn == 0 && self.last_move == 255 {
                    let num = rng.next_u32() % 100;
                    if num < 33 { 1 } else if num < 66 { 2 } else { 3 }
                } else {
                    let mut num = rng.next_u32() % 100;
                    let mut guard = 0u32;
                    loop {
                        guard += 1;
                        if guard > 64 {
                            break 2;
                        }
                        if num < 10 {
                            if self.last_move != 0 { break 0; }
                            num = 10 + rng.next_u32() % 90;
                        } else if num < 20 {
                            if self.charge_count == 0 && self.last_move != 4 {
                                break 4;
                            } else if rng.next_u32() % 100 < 10 {
                                break 0;
                            } else {
                                num = 20 + rng.next_u32() % 80;
                            }
                        } else if num < 40 {
                            if self.last_move != 3 {
                                break 3;
                            } else if rng.next_u32() % 100 < 40 {
                                num = rng.next_u32() % 20;
                            } else {
                                num = 40 + rng.next_u32() % 60;
                            }
                        } else if num < 70 {
                            if self.last_move != 1 {
                                break 1;
                            } else if rng.next_u32() % 100 < 30 {
                                break 2;
                            } else {
                                num = rng.next_u32() % 40;
                            }
                        } else if self.last_move != 2 {
                            break 2;
                        } else {
                            num = rng.next_u32() % 70;
                        }
                    }
                };
                match mk {
                    0 => {
                        self.intent = Intent::Attack; // Big Hit (32/38)
                        self.intent_damage = big_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(0);
                    }
                    1 => {
                        self.intent = Intent::Attack; // Multi Strike (7x3 / 9x3)
                        self.intent_damage = multi_dmg;
                        self.intent_hits = 3;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    2 => {
                        self.intent = Intent::AttackDefend; // Flail (15+15blk / 16+16blk)
                        self.intent_damage = flail_val;
                        self.intent_hits = 1;
                        self.intent_block = flail_val;
                        self.record_move(2);
                    }
                    3 => {
                        self.intent = Intent::AttackDebuff; // Wither (10/12 + 2 Weak + 2 Vuln)
                        self.intent_damage = wither_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                    _ => {
                        // Parasite latch (`charge_count = 1`) happens in game.rs upon execution,
                        // NOT here, so Reactive rerolls don't prematurely consume Implant.
                        self.intent = Intent::Debuff; // Implant (Parasite curse)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(4);
                    }
                }
            }
            "TimeEater" => {
                let reverb_dmg = if a >= 4 { 8 } else { 7 };
                let slam_dmg = if a >= 4 { 32 } else { 26 };
                if !self.phase2 && self.current_hp < self.max_hp / 2 {
                    self.phase2 = true;
                    self.move_idx = 1;
                    self.intent = Intent::Buff; // Haste (heal to 50%, cleanse, A19+: +32 Block)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = if a >= 19 { 32 } else { 0 };
                    self.record_move(5);
                } else {
                    let mut num = (rng.next_u32() % 100) as i32;
                    let mut guard = 0;
                    let mk = loop {
                        guard += 1;
                        if guard > 32 {
                            break 2;
                        }
                        if num < 45 {
                            if !self.last_two_moves(2) {
                                break 2;
                            }
                            num = 50 + (rng.next_u32() % 50) as i32;
                        } else if num < 80 {
                            if !self.last_move(4) {
                                break 4;
                            }
                            if (rng.next_u32() % 100) < 66 {
                                break 2;
                            }
                            break 3;
                        } else {
                            if !self.last_move(3) {
                                break 3;
                            }
                            num = (rng.next_u32() % 75) as i32;
                        }
                    };
                    match mk {
                        2 => {
                            self.intent = Intent::Attack; // Reverb (7x3 / 8x3)
                            self.intent_damage = reverb_dmg;
                            self.intent_hits = 3;
                            self.intent_block = 0;
                            self.record_move(2);
                        }
                        4 => {
                            self.intent = Intent::AttackDebuff; // Head Slam (26/32 + DR1 [+2 Slimed A19+])
                            self.intent_damage = slam_dmg;
                            self.intent_hits = 1;
                            self.intent_block = 0;
                            self.record_move(4);
                        }
                        _ => {
                            self.intent = Intent::Debuff; // Ripple (20 Block + Vuln 1 + Weak 1 [+Frail 1 A19+])
                            self.intent_damage = 0;
                            self.intent_hits = 0;
                            self.intent_block = 20;
                            self.record_move(3);
                        }
                    }
                }
            }
            "AwakenedOne" => {
                // Attack base damages NEVER scale across A0-A20; A4+ grants +2 starting Str.
                if self.move_idx == 5 {
                    self.phase2 = true;
                    self.intent = Intent::Attack; // Dark Echo (40)
                    self.intent_damage = 40;
                    self.intent_hits = 1;
                    self.intent_block = 0;
                    self.record_move(5);
                } else if self.phase2 || self.move_idx == 10 {
                    self.phase2 = true;
                    let num = rng.next_u32() % 100;
                    let mk = if num < 50 {
                        if !self.last_two_moves(6) { 6 } else { 8 }
                    } else if !self.last_two_moves(8) {
                        8
                    } else {
                        6
                    };
                    if mk == 6 {
                        self.intent = Intent::AttackDebuff; // Sludge (18 + 1 Void to draw pile)
                        self.intent_damage = 18;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(6);
                    } else {
                        self.intent = Intent::Attack; // Tackle (10x3)
                        self.intent_damage = 10;
                        self.intent_hits = 3;
                        self.intent_block = 0;
                        self.record_move(8);
                    }
                } else {
                    let mk = if self.turn == 0 && self.last_move == 255 {
                        1
                    } else {
                        let num = rng.next_u32() % 100;
                        if num < 25 {
                            if !self.last_move(2) { 2 } else { 1 }
                        } else if !self.last_two_moves(1) {
                            1
                        } else {
                            2
                        }
                    };
                    if mk == 1 {
                        self.intent = Intent::Attack; // Slash (20)
                        self.intent_damage = 20;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    } else {
                        self.intent = Intent::Attack; // Soul Strike (6x4)
                        self.intent_damage = 6;
                        self.intent_hits = 4;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                }
            }
            "Donu" => {
                if self.turn % 2 == 0 {
                    self.intent = Intent::Buff; // Circle of Power (+3 Str all)
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                } else {
                    self.intent = Intent::Attack; // Beam (10x2, A4+: 12x2)
                    self.intent_damage = if a >= 4 { 12 } else { 10 };
                    self.intent_hits = 2;
                    self.intent_block = 0;
                }
            }
            "Deca" => {
                if self.turn % 2 == 0 {
                    self.intent = Intent::AttackDebuff; // Beam (10x2 / 12x2 + 2 Dazed)
                    self.intent_damage = if a >= 4 { 12 } else { 10 };
                    self.intent_hits = 2;
                    self.intent_block = 0;
                } else {
                    // Square of Protection: +16 Block to all (A19+: DEFEND_BUFF +3 Plated Armor to all)
                    self.intent = if a >= 19 { Intent::Buff } else { Intent::Defend };
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 16;
                }
            }

            // ==================== ACT 4 ====================
            "SpireShield" => {
                let bash_dmg = if a >= 3 { 14 } else { 12 };
                let smash_dmg = if a >= 3 { 38 } else { 34 };
                let m3 = self.turn % 3;
                let mk = if m3 == 0 {
                    if rng.next_u32() % 2 == 0 { 2 } else { 1 }
                } else if m3 == 1 {
                    if !self.last_move(1) { 1 } else { 2 }
                } else {
                    3
                };
                match mk {
                    1 => {
                        self.intent = Intent::AttackDebuff; // Bash (12/14 + -1 Focus/Str)
                        self.intent_damage = bash_dmg;
                        self.intent_hits = 1;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    2 => {
                        self.intent = Intent::Defend; // Fortify (+30 Block all)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 30;
                        self.record_move(2);
                    }
                    _ => {
                        self.intent = Intent::AttackDefend; // Smash (34/38 + dmg/99 Block)
                        self.intent_damage = smash_dmg;
                        self.intent_hits = 1;
                        // Store base dmg at <A18 for obs parity; game.rs uses exact calculated output.
                        self.intent_block = if a >= 18 { 99 } else { smash_dmg };
                        self.record_move(3);
                    }
                }
            }
            "SpireSpear" => {
                let burn_dmg = if a >= 3 { 6 } else { 5 };
                let skewer_hits = if a >= 3 { 4 } else { 3 };
                let m3 = self.turn % 3;
                let mk = if m3 == 0 {
                    if !self.last_move(1) { 1 } else { 2 }
                } else if m3 == 1 {
                    3
                } else if rng.next_u32() % 2 == 0 {
                    2
                } else {
                    1
                };
                match mk {
                    1 => {
                        self.intent = Intent::AttackDebuff; // Burn Strike (5x2 / 6x2 + 2 Burns)
                        self.intent_damage = burn_dmg;
                        self.intent_hits = 2;
                        self.intent_block = 0;
                        self.record_move(1);
                    }
                    2 => {
                        self.intent = Intent::Buff; // Piercer (+2 Str all)
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(2);
                    }
                    _ => {
                        self.intent = Intent::Attack; // Skewer (10x3, A3+: 10x4)
                        self.intent_damage = 10;
                        self.intent_hits = skewer_hits;
                        self.intent_block = 0;
                        self.record_move(3);
                    }
                }
            }
            "CorruptHeart" => {
                let blood_hits = if a >= 4 { 15 } else { 12 };
                let echo_dmg = if a >= 4 { 45 } else { 40 };
                if self.turn == 0 {
                    self.intent = Intent::Debuff; // Debilitate
                    self.intent_damage = 0;
                    self.intent_hits = 0;
                    self.intent_block = 0;
                    self.record_move(3);
                } else {
                    let sub_turn = (self.turn - 1) % 3;
                    let blood = |m: &mut Monster| {
                        m.intent = Intent::Attack; // Blood Shots (2x12, A4+: 2x15)
                        m.intent_damage = 2;
                        m.intent_hits = blood_hits;
                        m.intent_block = 0;
                        m.record_move(1);
                    };
                    let echo = |m: &mut Monster| {
                        m.intent = Intent::Attack; // Echo (40, A4+: 45)
                        m.intent_damage = echo_dmg;
                        m.intent_hits = 1;
                        m.intent_block = 0;
                        m.record_move(2);
                    };
                    if sub_turn == 0 {
                        if (rng.next_u32() & 1) == 0 { blood(self) } else { echo(self) }
                    } else if sub_turn == 1 {
                        if self.move_idx != 2 { echo(self) } else { blood(self) }
                    } else {
                        self.intent = Intent::Buff;
                        self.intent_damage = 0;
                        self.intent_hits = 0;
                        self.intent_block = 0;
                        self.record_move(4);
                    }
                }
            }

            _ => {
                // Generic monster intent
                if self.turn % 2 == 0 {
                    self.intent = Intent::Attack;
                    self.intent_damage = (7 + self.turn / 2).max(1);
                    self.intent_hits = 1;
                } else {
                    self.intent = Intent::AttackDefend;
                    self.intent_damage = (5).max(1);
                    self.intent_hits = 1;
                    self.intent_block = 6;
                }
            }
        }
    }

    pub fn get_monster_id(&self) -> usize {
        get_monster_id_by_name(&self.name)
    }

    pub fn encode_monster_buffs(&self, out: &mut [f32]) {
        let name = self.name.replace(" ", "").to_lowercase();
        if self.enrage > 0 {
            out[0] = (self.enrage as f32 / 5.0).clamp(0.0, 2.0);
        } else if name.contains("gremlinnob") {
            out[0] = 0.4;
        }
        // Curiosity removed name fallback so Awakened One Phase 2 reads 0.0 cleanly.
        if self.curiosity { out[1] = 1.0; }
        if name.contains("chosen") { out[2] = 1.0; }
        // out[3]: Time Warp dynamic card counter (0.0..=1.0) is hydrated from Game::time_warp_count in Game::encode_state.
        if self.invincible_max > 0 {
            out[4] = (self.invincible as f32 / self.invincible_max as f32).clamp(0.0, 1.0);
        } else if name.contains("heart") {
            out[4] = 1.0;
        }
        // Epoch 6: remove bogus name fallbacks for Flight (grounded Byrd == 0.0),
        // Curl Up (triggered Louse == 0.0), and Intangible (Nemesis vulnerable turns == 0.0).
        if self.flight > 0 { out[5] = (self.flight as f32 / 4.0).clamp(0.0, 1.5); }
        if self.curl_up > 0 { out[6] = (self.curl_up as f32 / 15.0).clamp(0.0, 1.5); }
        if (name.contains("slime") || (name.contains("guardian") && !name.contains("spheric"))) && (self.current_hp as f32 / self.max_hp.max(1) as f32 <= 0.5) { out[7] = 1.0; }
        if name.contains("exploder") && self.turn >= 2 { out[8] = 1.0; }
        if self.thorns > 0 {
            out[9] = (self.thorns as f32 / 10.0).clamp(0.0, 2.0);
        } else if name.contains("spiker") {
            out[9] = 0.3;
        }
        if self.artifact > 0 { out[10] = (self.artifact as f32 / 5.0).clamp(0.0, 2.0); }
        if self.intangible > 0 { out[11] = (self.intangible as f32 / 3.0).clamp(0.0, 1.5); }
        if self.barricade || name.contains("spheric") { out[12] = 1.0; }
        // Epoch 6: continuous signed normalized monster strength (Disarm negative -> <0, Enrage/Ritual -> >0).
        if self.strength != 0 { out[13] = (self.strength as f32 / 20.0).clamp(-1.0, 1.0); }
        if self.ritual > 0 {
            out[14] = (self.ritual as f32 / 5.0).clamp(0.0, 2.0);
        } else if name.contains("cultist") {
            out[14] = 0.6;
        }
        if self.metallicize > 0 { out[15] = (self.metallicize as f32 / 10.0).clamp(0.0, 2.0); }
        if self.plated_armor > 0 { out[16] = (self.plated_armor as f32 / 20.0).clamp(0.0, 2.0); }
        if self.vulnerable > 0 { out[17] = (self.vulnerable as f32 / 5.0).clamp(0.0, 2.0); }
        if self.weak > 0 { out[18] = (self.weak as f32 / 5.0).clamp(0.0, 2.0); }
        if self.poison > 0 { out[19] = (self.poison as f32 / 20.0).clamp(0.0, 2.0); }
        if self.spore_cloud > 0 {
            out[20] = (self.spore_cloud as f32 / 3.0).clamp(0.0, 2.0);
        } else if name.contains("fungi") {
            out[20] = 2.0 / 3.0;
        }
        if self.malleable > 0 {
            out[21] = (self.malleable as f32 / 10.0).clamp(0.0, 2.0);
        } else if name.contains("snakeplant") {
            out[21] = 0.3;
        }
        if self.painful_stabs || name.contains("bookofstabbing") { out[22] = 1.0; }
        if name.contains("looter") || name.contains("mugger") { out[23] = 1.0; }
        if name.contains("nemesis") { out[24] = 1.0; }
        if name.contains("lagavulin") && self.intent == Intent::Sleep { out[25] = 1.0; }
        if name.contains("sentry") || name.contains("sentries") { out[26] = 1.0; }
        if name.contains("spheric") { out[27] = 1.0; }
        if name.contains("snakeplant") { out[28] = 1.0; }
        if name.contains("snecko") { out[29] = 1.0; }
        if name.contains("bookofstabbing") { out[30] = 1.0; }
        if name.contains("gremlinleader") { out[31] = 1.0; }
        if name.contains("taskmaster") { out[32] = 1.0; }
        if name.contains("reptomancer") { out[33] = 1.0; }
        if name.contains("gianthead") { out[34] = 1.0; }
        if name.contains("darkling") { out[35] = 1.0; }
        if name.contains("spiker") { out[36] = 1.0; }
        if name.contains("repulsor") { out[37] = 1.0; }
        if name.contains("orbwalker") { out[38] = 1.0; }
        if self.is_boss { out[39] = 1.0; }
    }
}

/// AcidSlime_M / AcidSlime_L move-id -> telegraph.
///
/// Both sources share one table shape (AcidSlime_M.java:102-163 and
/// AcidSlime_L.java:148-208): byte 1 = Wound/Slime Tackle (ATTACK_DEBUFF +
/// `wound_count` Slimed), byte 2 = plain Tackle (ATTACK), byte 4 = Lick
/// (DEBUFF). Only the swing amounts differ, so they are parameters here:
/// `wound_dmg`/`wound_count` (W_TACKLE_DMG / WOUND_COUNT) and `tackle_dmg`
/// (N_TACKLE_DMG), all read from each file's A0 branch.
pub(crate) fn acid_slime_ml_intent(m: &mut Monster, mk: u8, wound_dmg: i32, wound_count: i32, tackle_dmg: i32) {
    match mk {
        1 => {
            m.intent = Intent::AttackDebuff; // Wound Tackle (dmg + Slimed)
            m.intent_damage = wound_dmg;
            m.intent_hits = 1;
            m.intent_slimed = wound_count;
            m.record_move(1);
        }
        2 => {
            m.intent = Intent::Attack; // Tackle (dmg)
            m.intent_damage = tackle_dmg;
            m.intent_hits = 1;
            m.intent_slimed = 0;
            m.record_move(2);
        }
        _ => {
            m.intent = Intent::Debuff; // Lick (Weak)
            m.intent_damage = 0;
            m.intent_hits = 0;
            m.intent_slimed = 0;
            m.record_move(4);
        }
    }
}

/// SpikeSlime_M / SpikeSlime_L: 30% Flame Tackle / 70% Frail Lick.
///
/// SpikeSlime_M.java:137-146 and SpikeSlime_L.java:87-112 at ascension 0 share
/// one table (the A>=17 variant at M:139-147 / L:89-... differs and is skipped):
///   num < 30 -> Flame Tackle (ATTACK_DEBUFF) unless the last two moves were both
///               Flame Tackles, in which case Lick
///   num >= 30 -> Lick (DEBUFF) unless the last two moves were both Licks, in
///               which case Flame Tackle
/// takeTurn ends with RollMoveAction (M:L84 / L:L121), so getMove drives every
/// turn. A0 amounts: M = TACKLE 8 + WOUND_COUNT 1 + FRAIL_TURNS 1 (L38-41),
/// L = TACKLE 16 + WOUND_COUNT 2 + FRAIL_TURNS 3 (L53-58); FLAME_TACKLE byte 1,
/// FRAIL_LICK byte 4.
///
/// GAP (flagged, out of scope): the Lick's Frail is applied by game.rs's
/// `Intent::Debuff` arm, which has no SpikeSlime entry, so the telegraph is
/// faithful but the player-side Frail is not yet applied.
pub(crate) fn spike_slime_ml_intent(m: &mut Monster, rng: &mut Xoshiro256PlusPlus, tackle_dmg: i32, slimed: i32) {
    let mk = {
        let num = rng.next_u32() % 100;
        let forbid_lick = if m.ascension_level >= 17 {
            m.last_move(4)
        } else {
            m.last_two_moves(4)
        };
        if num < 30 {
            if m.last_two_moves(1) { 4 } else { 1 }
        } else if forbid_lick {
            1
        } else {
            4
        }
    };
    match mk {
        1 => {
            m.intent = Intent::AttackDebuff; // Flame Tackle (dmg + Slimed)
            m.intent_damage = tackle_dmg;
            m.intent_hits = 1;
            m.intent_slimed = slimed;
            m.record_move(1);
        }
        _ => {
            m.intent = Intent::Debuff; // Lick (Frail)
            m.intent_damage = 0;
            m.intent_hits = 0;
            m.intent_slimed = 0;
            m.record_move(4);
        }
    }
}

pub fn get_monster_id_by_name(name: &str) -> usize {
    let clean = name.replace(" ", "").to_lowercase();
    if clean.contains("cultist") { 0 }
    else if clean.contains("jawworm") { 1 }
    else if clean.contains("lousenormal") || clean == "louse" { 2 }
    else if clean.contains("lousedefensive") { 3 }
    else if clean.contains("acidslime_s") || clean == "acidslimes" { 4 }
    else if clean.contains("acidslime_m") || clean == "acidslimem" { 5 }
    else if clean.contains("acidslime_l") || clean == "acidslimel" { 6 }
    else if clean.contains("spikeslime_s") || clean == "spikeslimes" { 7 }
    else if clean.contains("spikeslime_m") || clean == "spikeslimem" { 8 }
    else if clean.contains("spikeslime_l") || clean == "spikeslimel" { 9 }
    else if clean.contains("slaverred") || clean == "redslaver" { 10 }
    else if clean.contains("slaverblue") || clean == "blueslaver" { 11 }
    else if clean.contains("fungibeast") || clean == "fungi" { 12 }
    else if clean.contains("looter") { 13 }
    else if clean.contains("mugger") { 14 }
    else if clean.contains("gremlinfat") { 15 }
    else if clean.contains("gremlinsneaky") { 16 }
    else if clean.contains("gremlinwizard") { 17 }
    else if clean.contains("gremlinangry") || clean.contains("gremlinwarrior") { 18 }
    else if clean.contains("gremlintsundere") || clean.contains("shieldgremlin") { 19 }
    else if clean.contains("gremlinnob") || clean == "nob" { 20 }
    else if clean.contains("lagavulin") { 21 }
    else if clean.contains("sentry") || clean.contains("sentries") { 22 }
    else if clean.contains("slimeboss") { 23 }
    else if clean.contains("theguardian") || clean == "guardian" { 24 }
    else if clean.contains("hexaghost") { 25 }
    else if clean.contains("byrd") { 26 }
    else if clean.contains("chosen") { 27 }
    else if clean.contains("shelledparasite") || clean.contains("parasite") { 28 }
    else if clean.contains("sphericguardian") || clean.contains("spheric") { 29 }
    else if clean.contains("snakeplant") { 30 }
    else if clean.contains("snecko") { 31 }
    else if clean.contains("centurion") { 32 }
    else if clean.contains("healer") || clean.contains("mystic") { 33 }
    else if clean.contains("bookofstabbing") { 34 }
    else if clean.contains("gremlinleader") { 35 }
    else if clean.contains("taskmaster") { 36 }
    else if clean.contains("champ") { 37 }
    else if clean.contains("bronzeautomaton") || clean.contains("automaton") { 38 }
    else if clean.contains("thecollector") || clean.contains("collector") { 39 }
    else if clean.contains("darkling") { 40 }
    else if clean.contains("orbwalker") { 41 }
    else if clean.contains("exploder") { 42 }
    else if clean.contains("spiker") { 43 }
    else if clean.contains("repulsor") { 44 }
    else if clean.contains("maw") { 45 }
    else if clean.contains("spiregrowth") || clean.contains("spheregirl") || clean.contains("spheres") { 46 }
    else if clean.contains("transient") { 47 }
    else if clean.contains("writhingmass") { 48 }
    else if clean.contains("gianthead") { 49 }
    else if clean.contains("nemesis") { 50 }
    else if clean.contains("reptomancer") { 51 }
    else if clean.contains("timeeater") { 52 }
    else if clean.contains("awakenedone") || clean.contains("awakened") { 53 }
    else if clean.contains("donu") { 54 }
    else if clean.contains("deca") { 55 }
    else if clean.contains("spireguard") || clean.contains("shield") { 56 }
    else if clean.contains("spirespear") || clean.contains("spear") { 57 }
    else if clean.contains("corruptheart") || clean.contains("heart") { 58 }
    else { 59 }
}

#[cfg(test)]
mod fidelity15_monster_tests {
    use super::*;
    use crate::game::Game;
    use crate::card::{Card, CardId};
    use rand_xoshiro::rand_core::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn test_byrd_flight_reduction_and_grounded_stun() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut byrd = Monster::new("Byrd", 1.0, &mut rng);
        assert_eq!(byrd.flight, 3);
        let init_hp = byrd.current_hp;

        // Hit 1: 10 dmg -> halved to 5
        let d1 = byrd.take_damage(10);
        assert_eq!(d1, 5);
        assert_eq!(byrd.current_hp, init_hp - 5);
        assert_eq!(byrd.flight, 2);
        assert_ne!(byrd.intent, Intent::Stun);

        // Hit 2: 10 dmg -> halved to 5
        let d2 = byrd.take_damage(10);
        assert_eq!(d2, 5);
        assert_eq!(byrd.flight, 1);

        // Hit 3: 10 dmg -> halved to 5; flight drops to 0, Byrd is grounded & stunned!
        let d3 = byrd.take_damage(10);
        assert_eq!(d3, 5);
        assert_eq!(byrd.flight, 0);
        assert_eq!(byrd.intent, Intent::Stun);
        assert_eq!(byrd.intent_damage, 0);
        assert_eq!(byrd.move_idx, 4);

        // Hit 4: Byrd is grounded, no longer enjoys 50% damage reduction!
        let hp_before = byrd.current_hp;
        let d4 = byrd.take_damage(10);
        assert_eq!(d4, 10);
        assert_eq!(byrd.current_hp, hp_before - 10);

        // Byrd turn 1 (executes stun, then rolls grounded Headbutt)
        byrd.turn += 1;
        byrd.roll_intent(80, &mut rng);
        assert_eq!(byrd.intent, Intent::Attack);
        assert_eq!(byrd.intent_damage, 3);
        assert_eq!(byrd.move_idx, 5);

        // Byrd turn 2 (Headbutt executed, rolls Fly preparation: Intent::Unknown)
        byrd.turn += 1;
        byrd.roll_intent(80, &mut rng);
        assert_eq!(byrd.intent, Intent::Unknown);
        assert_eq!(byrd.move_idx, 2);

        // Byrd turn 3 (takes flight, restores 3 flight stacks, rolls airborne move)
        byrd.turn += 1;
        byrd.roll_intent(80, &mut rng);
        assert_eq!(byrd.flight, 3);
        assert!(byrd.move_idx == 1 || byrd.move_idx == 3 || byrd.move_idx == 6, "Byrd must roll a valid airborne move");
    }

    #[test]
    fn test_slime_boss_midturn_interrupt_and_split() {
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(deck, vec!["SlimeBoss".to_string()], 1.0, 42, vec![]);
        assert_eq!(game.monsters[0].current_hp, 140);

        // Bring SlimeBoss below 50% HP (e.g. 65 HP remaining)
        game.monsters[0].take_damage(75);
        assert_eq!(game.monsters[0].current_hp, 65);
        // SlimeBoss intent is immediately interrupted to Unknown (Split) mid-turn!
        assert_eq!(game.monsters[0].intent, Intent::Unknown);
        assert_eq!(game.monsters[0].intent_damage, 0);
        assert_eq!(game.monsters[0].move_idx, 3);

        // End player turn: SlimeBoss should NOT attack the player, but split!
        let player_hp_before = game.player.current_hp;
        game.end_player_turn();

        // Player took 0 damage from SlimeBoss
        assert_eq!(game.player.current_hp, player_hp_before);
        // Boss is no longer alive
        assert!(!game.monsters[0].alive);
        // Two Large Slimes spawned in [SpikeSlime_L, AcidSlime_L] order, with 65 HP each
        assert_eq!(game.monsters.len(), 3);
        assert_eq!(game.monsters[1].name, "SpikeSlime_L");
        assert_eq!(game.monsters[1].current_hp, 65);
        assert_eq!(game.monsters[2].name, "AcidSlime_L");
        assert_eq!(game.monsters[2].current_hp, 65);
    }

    #[test]
    fn test_lagavulin_sleep_and_wake_fidelity() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut laga = Monster::new("Lagavulin", 1.0, &mut rng);
        assert_eq!(laga.block, 8);
        assert_eq!(laga.metallicize, 8);
        assert_eq!(laga.intent, Intent::Sleep);

        // 1. Damage less than block (e.g. 5 dmg): absorbed by block, does NOT wake up
        laga.take_damage(5);
        assert_eq!(laga.block, 3);
        assert_eq!(laga.intent, Intent::Sleep);
        assert_eq!(laga.move_idx, 0);

        // 2. Damage breaking block and touching HP (e.g. 10 dmg against 3 block -> 7 HP dmg):
        // Wakes up startled! Immediately flips intent to STUN for current turn and strips metallicize!
        laga.take_damage(10);
        assert_eq!(laga.block, 0);
        assert_eq!(laga.intent, Intent::Stun);
        assert_eq!(laga.intent_damage, 0);
        assert_eq!(laga.metallicize, 0);
        assert_eq!(laga.move_idx, 1);

        // Turn ends, next turn begins (turn = 1):
        laga.turn = 1;
        laga.roll_intent(80, &mut rng);
        assert_eq!(laga.intent, Intent::Attack);
        assert_eq!(laga.intent_damage, 18);

        // Turn 2: Attack again (18 dmg)
        laga.turn = 2;
        laga.roll_intent(80, &mut rng);
        assert_eq!(laga.intent, Intent::Attack);
        assert_eq!(laga.intent_damage, 18);

        // Turn 3: Siphon Soul (Debuff)
        laga.turn = 3;
        laga.roll_intent(80, &mut rng);
        assert_eq!(laga.intent, Intent::Debuff);
        assert_eq!(laga.intent_damage, 0);

        // Turn 4: Attacks again
        laga.turn = 4;
        laga.roll_intent(80, &mut rng);
        assert_eq!(laga.intent, Intent::Attack);
        assert_eq!(laga.intent_damage, 18);
    }

    #[test]
    fn test_nemesis_intangible_turn_parity() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut nemesis = Monster::new("Nemesis", 1.0, &mut rng);

        // Turn 0 (First turn in real game): no intangible
        nemesis.turn = 0;
        nemesis.roll_intent(80, &mut rng);
        assert_eq!(nemesis.intangible, 0);
        let hp0 = nemesis.current_hp;
        nemesis.take_damage(20);
        assert_eq!(nemesis.current_hp, hp0 - 20);

        // Turn 1 (Second turn in real game): Intangible active!
        nemesis.turn = 1;
        nemesis.roll_intent(80, &mut rng);
        assert_eq!(nemesis.intangible, 1);
        let hp1 = nemesis.current_hp;
        nemesis.take_damage(20);
        assert_eq!(nemesis.current_hp, hp1 - 1); // 20 reduced to 1!

        // Turn 2 (Third turn in real game): Intangible drops!
        nemesis.turn = 2;
        nemesis.roll_intent(80, &mut rng);
        assert_eq!(nemesis.intangible, 0);
        let hp2 = nemesis.current_hp;
        nemesis.take_damage(20);
        assert_eq!(nemesis.current_hp, hp2 - 20);
    }

    #[test]
    fn test_snake_plant_malleable_reset() {
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(deck, vec!["SnakePlant".to_string()], 1.0, 42, vec![]);
        assert_eq!(game.monsters[0].malleable, 3);

        // Hit SnakePlant twice: malleable increases to 5
        game.monsters[0].take_damage(10);
        assert_eq!(game.monsters[0].malleable, 4);
        game.monsters[0].take_damage(10);
        assert_eq!(game.monsters[0].malleable, 5);

        // Run monster turn: malleable resets to 3!
        game.run_monster_turn();
        assert_eq!(game.monsters[0].malleable, 3);
    }

    #[test]
    fn test_shelled_parasite_plated_armor() {
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(deck, vec!["Shelled Parasite".to_string()], 1.0, 42, vec![]);
        assert_eq!(game.monsters[0].plated_armor, 14);
        assert_eq!(game.monsters[0].block, 14, "Must start with 14 block per usePreBattleAction");

        // Hit with 10 damage: absorbed by starting block (14 -> 4), plated armor stays 14!
        game.monsters[0].take_damage(10);
        assert_eq!(game.monsters[0].block, 4);
        assert_eq!(game.monsters[0].plated_armor, 14, "Plated armor must not drop when damage is blocked");

        // Hit with 14 damage: breaks remaining 4 block, deals 10 unblocked HP damage -> plated armor drops to 13
        game.monsters[0].take_damage(14);
        assert_eq!(game.monsters[0].block, 0);
        assert_eq!(game.monsters[0].plated_armor, 13);

        // Hit again with unblocked damage: drops to 12
        game.monsters[0].take_damage(10);
        assert_eq!(game.monsters[0].plated_armor, 12);

        // Monster turn: grants block equal to plated armor (12)
        game.monsters[0].block = 0;
        game.run_monster_turn();
        assert!(game.monsters[0].block >= 12);
    }

    #[test]
    fn test_byrd_multihit_flight_reduction() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut byrd = Monster::new("Byrd", 1.0, &mut rng);
        assert_eq!(byrd.flight, 3);
        let init_hp = byrd.current_hp;

        // Pummel deals 4 hits of 4 unblocked damage
        // Hit 1: 4 dmg / 2 = 2 dmg taken, flight drops 3 -> 2
        byrd.take_damage(4);
        assert_eq!(byrd.flight, 2);
        assert_eq!(byrd.current_hp, init_hp - 2);

        // Hit 2: 4 dmg / 2 = 2 dmg taken, flight drops 2 -> 1
        byrd.take_damage(4);
        assert_eq!(byrd.flight, 1);
        assert_eq!(byrd.current_hp, init_hp - 4);

        // Hit 3: 4 dmg / 2 = 2 dmg taken, flight drops 1 -> 0 -> GROUNDED & STUNNED!
        byrd.take_damage(4);
        assert_eq!(byrd.flight, 0);
        assert_eq!(byrd.intent, Intent::Stun);
        assert_eq!(byrd.current_hp, init_hp - 6);

        // Hit 4: Byrd is now grounded! Full 4 damage taken (no 50% flight reduction)
        byrd.take_damage(4);
        assert_eq!(byrd.flight, 0);
        assert_eq!(byrd.current_hp, init_hp - 10);
    }

    #[test]
    fn test_gremlin_warrior_instant_anger() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut gw = Monster::new("GremlinWarrior", 1.0, &mut rng);
        assert_eq!(gw.strength, 0);
        assert_eq!(gw.angry, 1);

        // Hit 1: gains 1 Strength immediately
        gw.take_damage(5);
        assert_eq!(gw.strength, 1);

        // Hit 2: gains 1 Strength immediately
        gw.take_damage(5);
        assert_eq!(gw.strength, 2);

        // Hit 3: gains 1 Strength immediately
        gw.take_damage(5);
        assert_eq!(gw.strength, 3);
    }

    #[test]
    fn test_time_eater_time_warp_twelve_cards() {
        let deck = vec![Card::new(CardId::Defend_R, false); 30];
        let mut game = Game::new(deck, vec!["TimeEater".to_string()], 1.0, 42, vec![]);
        assert!(game.monsters[0].time_warp);
        assert_eq!(game.monsters[0].strength, 0);
        assert_eq!(game.time_warp_count, 0);

        // Give player ample energy and cards in hand
        game.player.energy = 50;
        game.player.hand = vec![Card::new(CardId::Defend_R, false); 15].into();

        let start_turn = game.turn;

        // Play 11 cards (Defend_R, hand index 0)
        for _ in 0..11 {
            game.apply_action(0); // Card in slot 0
        }
        assert_eq!(game.time_warp_count, 11);
        assert_eq!(game.turn, start_turn);
        assert_eq!(game.monsters[0].strength, 0);

        // Play 12th card -> triggers Time Warp: +2 Str, force ends player turn!
        game.apply_action(0);
        assert_eq!(game.time_warp_count, 0);
        assert_eq!(game.monsters[0].strength, 2);
        assert_eq!(game.turn, start_turn + 1); // Turn advanced because player turn ended!
    }

    #[test]
    fn test_awakened_one_rebirth() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut ao = Monster::new("AwakenedOne", 1.0, &mut rng);
        assert_eq!(ao.current_hp, 300);
        assert!(ao.curiosity);

        ao.vulnerable = 2;
        ao.weak = 2;

        // Deal fatal damage (350 >= 300) — returned hp_dealt is capped at prev_hp (300)
        let dealt = ao.take_damage(350);
        assert_eq!(dealt, 300);

        // Enters 0-damage rebirth animation (half_dead=true, alive=false)
        assert!(!ao.alive);
        assert!(ao.half_dead);
        assert_eq!(ao.current_hp, 0);
        assert!(!ao.curiosity); // Curiosity removed
        assert_eq!(ao.vulnerable, 0); // Debuffs cleansed
        assert_eq!(ao.weak, 0);
        assert_eq!(ao.move_idx, 3); // Move 3 (Rebirth animation)
        assert_eq!(ao.intent, Intent::Unknown);
        assert_eq!(ao.intent_damage, 0);

        // Now test full combat turn rebirth:
        let deck = vec![Card::new(CardId::Strike_R, false); 30];
        let mut game = Game::new(deck, vec!["AwakenedOne".to_string()], 1.0, 42, vec![]);
        game.monsters[0].take_damage(350);
        assert!(game.monsters[0].half_dead);
        assert!(!game.monsters[0].alive);

        // Monster turn runs: 0 damage dealt during rebirth turn, revives at end of round
        let p_hp = game.player.current_hp;
        game.run_monster_turn();
        assert_eq!(game.player.current_hp, p_hp, "Rebirth turn deals 0 damage to player");
        assert!(game.monsters[0].alive);
        assert!(!game.monsters[0].half_dead);
        assert_eq!(game.monsters[0].current_hp, 300);
        assert!(game.monsters[0].phase2);
        // Telegraphed Dark Echo (40 dmg) for the NEXT turn!
        assert_eq!(game.monsters[0].intent, Intent::Attack);
        assert_eq!(game.monsters[0].intent_damage, 40);
    }

    #[test]
    fn test_collector_block_and_revive() {
        let deck = vec![Card::new(CardId::Strike_R, false); 30];
        let mut game = Game::new(
            deck,
            vec!["TorchHead".to_string(), "TorchHead".to_string(), "TheCollector".to_string()],
            1.0,
            42,
            vec![],
        );
        let col = &game.monsters[2];
        assert_eq!(col.name, "TheCollector");

        // Turn 0: Collector rolls Spawn (Intent::Unknown 0 dmg)
        assert_eq!(col.intent, Intent::Unknown);
        assert_eq!(col.intent_damage, 0);

        // Turn 1: Test Move 3: Mega Buff (+3 Str all allies, +15 Block self)
        game.monsters[2].turn = 1;
        game.monsters[2].move_idx = 3;
        game.monsters[2].intent = Intent::Buff;
        game.monsters[2].intent_damage = 0;
        game.monsters[2].intent_block = 15;

        // Run monster turn: Collector gains 15 block and allies gain 3 strength
        game.run_monster_turn();
        assert_eq!(game.monsters[2].block, 15);
        assert_eq!(game.monsters[0].strength, 3);
        assert_eq!(game.monsters[1].strength, 3);

        // Kill TorchHeads
        game.monsters[0].alive = false;
        game.monsters[1].alive = false;

        // Arm Revive (move_idx = 5) and verify roll_intent sets move_idx = 55 (Intent::Unknown)
        game.monsters[2].move_idx = 5;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        game.monsters[2].roll_intent(80, &mut rng);
        assert_eq!(game.monsters[2].move_idx, 55, "roll_intent on armed revive must transition to sentinel 55");
        assert_eq!(game.monsters[2].intent, Intent::Unknown);

        game.run_monster_turn();

        // Dead TorchHeads should now be resurrected with fresh stats (38..=40 HP, 7 dmg)!
        assert!(game.monsters[0].alive);
        assert!((38..=40).contains(&game.monsters[0].current_hp));
        assert_eq!(game.monsters[0].intent, Intent::Attack);
        assert_eq!(game.monsters[0].intent_damage, 7);
        assert_eq!(game.monsters[0].strength, 0);
        assert!(game.monsters[1].alive);
        assert!((38..=40).contains(&game.monsters[1].current_hp));
        assert_eq!(game.monsters[1].intent, Intent::Attack);
        assert_eq!(game.monsters[1].intent_damage, 7);
        assert_eq!(game.monsters[1].strength, 0);
    }

    #[test]
    fn test_snecko_confusion_and_corruption() {
        let deck = vec![Card::new(CardId::Strike_R, false); 30];
        let mut game = Game::new(deck, vec!["Snecko".to_string()], 1.0, 42, vec![]);
        assert!(!game.player.confused);

        // Snecko turn 0: Perplexing Glare applies Confused
        game.run_monster_turn();
        assert!(game.player.confused);

        // Draw cards under Confusion: base cost >= 0 should be randomized 0..=3
        game.player.hand.clear();
        game.player.draw_cards(5, &mut game.rng);
        for c in &game.player.hand {
            assert!(c.cost_override.is_some());
            let cost = c.cost_override.unwrap();
            assert!(cost >= 0 && cost <= 3);
        }

        // Under Corruption, Skill cards cost 0 regardless of Confusion cost_override
        let mut skill_card = Card::new(CardId::Defend_R, false);
        skill_card.cost_override = Some(3);
        game.player.hand.push(skill_card);
        game.player.corruption = true;

        let _actions = game.valid_actions();
        // Even with 0 energy, a 0-cost skill should be playable under Corruption
        game.player.energy = 0;
        let actions_zero_energy = game.valid_actions();
        let defend_idx = game.player.hand.len() - 1;
        assert!(actions_zero_energy.contains(&(40 + defend_idx)));
    }

    #[test]
    fn test_donu_and_deca_fidelity() {
        let deck = vec![Card::new(CardId::Strike_R, false); 30];
        let mut game = Game::new(deck, vec!["Donu".to_string(), "Deca".to_string()], 1.0, 42, vec![]);
        // Both start with 2 Artifact charges
        assert_eq!(game.monsters[0].artifact, 2);
        assert_eq!(game.monsters[1].artifact, 2);

        // Turn 0: Donu uses Circle of Power (Buff), Deca uses Beam (AttackDebuff)
        assert_eq!(game.monsters[0].intent, Intent::Buff);
        assert_eq!(game.monsters[1].intent, Intent::AttackDebuff);

        game.player.block = 100; // prevent player death
        game.run_monster_turn();

        // Circle of Power gave +3 Strength to BOTH Donu and Deca!
        assert_eq!(game.monsters[0].strength, 3);
        assert_eq!(game.monsters[1].strength, 3);
        // Deca's Beam added 2 Dazed to discard pile
        assert_eq!(game.player.discard_pile.iter().filter(|c| c.id == CardId::Dazed).count(), 2);

        // Turn 1: Deca uses Defend (Square of Protection)
        assert_eq!(game.monsters[1].intent, Intent::Defend);
        let donu_pre_block = game.monsters[0].block;
        let deca_pre_block = game.monsters[1].block;
        game.run_monster_turn();
        // Both should gain 16 block
        assert_eq!(game.monsters[0].block, donu_pre_block + 16);
        assert_eq!(game.monsters[1].block, deca_pre_block + 16);
    }

    #[test]
    fn test_exploder_and_dagger_suicide() {
        let deck = vec![Card::new(CardId::Strike_R, false); 30];
        let mut game = Game::new(deck, vec!["Exploder".to_string(), "Dagger".to_string()], 1.0, 42, vec![]);
        game.player.block = 100;

        // Turn 0: Exploder does Slam (9), Dagger does Stab (9 + Wound)
        game.run_monster_turn();
        assert!(game.monsters[0].alive);
        assert!(game.monsters[1].alive);

        // Turn 1: Dagger explodes (25 dmg) and suicides!
        assert_eq!(game.monsters[1].intent_damage, 25);
        game.player.block = 100;
        game.run_monster_turn();
        assert!(!game.monsters[1].alive);
        assert_eq!(game.monsters[1].current_hp, 0);
        assert!(game.monsters[0].alive);

        // Turn 2: Exploder telegraphs Unknown (Explode) and explodes for 30 damage!
        assert_eq!(game.monsters[0].intent, Intent::Unknown);
        assert_eq!(game.monsters[0].intent_damage, 0);
        game.player.block = 100;
        game.run_monster_turn();
        assert!(!game.monsters[0].alive);
        assert_eq!(game.monsters[0].current_hp, 0);
        assert_eq!(game.player.block, 70, "Exploder suicide must deal 30 explosion damage");
    }

    #[test]
    fn test_time_eater_haste_and_ripple() {
        let deck = vec![Card::new(CardId::Strike_R, false); 30];
        let mut game = Game::new(deck, vec!["TimeEater".to_string()], 1.0, 42, vec![]);
        let initial_intent = game.monsters[0].intent;
        assert_eq!(game.monsters[0].current_hp, 456);
        assert_eq!(game.monsters[0].max_hp, 456);

        // Damage Time Eater below 50% HP mid-player-turn
        game.monsters[0].take_damage(250);
        assert_eq!(game.monsters[0].current_hp, 206);
        // Haste does NOT interrupt mid-turn! The scheduled attack/action is NOT cancelled!
        assert_eq!(game.monsters[0].intent, initial_intent);

        // Monster turn runs: Time Eater executes its scheduled action
        game.run_monster_turn();

        // At end of turn, Time Eater rolls Haste for NEXT turn!
        assert_eq!(game.monsters[0].intent, Intent::Buff);
        assert_eq!(game.monsters[0].move_idx, 5);
        assert!(game.monsters[0].phase2);

        // Next monster turn: Haste executes (heals to 228, cleanses debuffs)
        game.monsters[0].vulnerable = 2;
        game.monsters[0].weak = 2;
        game.monsters[0].poison = 10;
        let p_hp = game.player.current_hp;
        game.run_monster_turn();

        assert_eq!(game.monsters[0].current_hp, 228);
        assert_eq!(game.monsters[0].vulnerable, 0);
        assert_eq!(game.monsters[0].weak, 0);
        assert_eq!(game.monsters[0].poison, 0);
        assert_eq!(game.player.current_hp, p_hp, "Haste turn deals 0 damage");
    }


    #[test]
    fn test_gremlin_leader_minion_spawns_and_dynamic_moves() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(
            deck,
            vec!["GremlinLeader".to_string(), "GremlinFat".to_string(), "GremlinWarrior".to_string()],
            1.0,
            42,
            vec![],
        );
        assert_eq!(game.monsters.len(), 3);
        assert_eq!(game.monsters[0].name, "GremlinLeader");

        // 2 minions alive: roll_intent_with_minions(80, 2) rolls Rally/Encourage or Stab (never Summon)
        for _ in 0..20 {
            game.monsters[0].roll_intent_with_minions(80, 2, &mut rng);
            assert!(matches!(game.monsters[0].intent, Intent::Buff | Intent::AttackDefend | Intent::Attack));
            assert_ne!(game.monsters[0].move_idx, 10); // move_idx 10 is Summon
        }

        // Kill 1 minion: 1 minion alive
        game.monsters[1].alive = false;
        game.monsters[1].current_hp = 0;
        let mut seen_summon = false;
        for _ in 0..50 {
            game.monsters[0].roll_intent_with_minions(80, 1, &mut rng);
            if game.monsters[0].move_idx == 10 {
                seen_summon = true;
            }
        }
        assert!(seen_summon, "GremlinLeader should be able to summon with 1 minion");

        // Kill second minion: 0 minions alive
        game.monsters[2].alive = false;
        game.monsters[2].current_hp = 0;
        let mut summon_count = 0;
        for _ in 0..100 {
            game.monsters[0].last_move = 0;
            game.monsters[0].roll_intent_with_minions(80, 0, &mut rng);
            if game.monsters[0].move_idx == 10 {
                summon_count += 1;
            }
        }
        assert!(summon_count > 50, "GremlinLeader should strongly favor summon with 0 minions (75%)");

        // Execute Summon in game:
        game.monsters[0].intent = Intent::Unknown;
        game.monsters[0].move_idx = 10;
        game.run_monster_turn();

        // Vacant minion slots should now be repopulated!
        let living_minions = game.monsters.iter().skip(1).filter(|m| m.alive).count();
        assert!(living_minions >= 1, "Gremlin Leader summon must revive/spawn minions");

        // Encourage test: minions gain +3 Str and +6 Block, Leader gains +6 Block (not doubled)
        let str_before = game.monsters[1].strength;
        game.monsters[0].intent = Intent::AttackDefend;
        game.monsters[0].move_idx = 3;
        game.monsters[0].intent_block = 6;
        let leader_block_before = game.monsters[0].block;
        game.run_monster_turn();
        assert!(game.monsters[1].strength >= str_before + 3);
        assert!(game.monsters[1].block >= 6);
        assert_eq!(game.monsters[0].block - leader_block_before, 0, "Gremlin Leader must NOT receive block on Encourage (GremlinLeader.java line 110: if (m == this) continue)");
    }

    #[test]
    fn test_the_champ_limit_break_cleanse_and_execute_spam() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut champ = Monster::new("Champ", 1.0, &mut rng);
        assert_eq!(champ.current_hp, 420);
        assert_eq!(champ.max_hp, 420);
        assert!(!champ.phase2);

        // Inflict multiple debuffs and negative strength
        champ.vulnerable = 3;
        champ.weak = 2;
        champ.poison = 15;
        champ.strength = -4;

        // Damage below 50% HP (threshold is 210)
        champ.take_damage(220); // HP drops to 200
        assert_eq!(champ.current_hp, 200);

        // Real game parity (Champ.java): player damage does NOT trigger mid-turn interrupt.
        // Champ stays in phase 1 with debuffs intact until monster turn end (roll_intent).
        assert!(!champ.phase2);
        assert_eq!(champ.vulnerable, 3);
        assert_eq!(champ.weak, 2);
        assert_eq!(champ.poison, 15);
        assert_eq!(champ.strength, -4);

        // Turn end roll_intent triggers Phase 2 Limit Break:
        champ.roll_intent(80, &mut rng);
        assert!(champ.phase2);
        assert_eq!(champ.intent, Intent::Buff);
        assert_eq!(champ.move_idx, CHAMP_ANGER);
        // Champ.java parity: debuffs and negative strength are NOT cleansed at intent roll time.
        // They are cleansed when Move 7 executes on the monster turn in game.rs.
        assert_eq!(champ.vulnerable, 3, "Debuffs remain intact until takeTurn executes");
        assert_eq!(champ.weak, 2);
        assert_eq!(champ.poison, 15);
        assert_eq!(champ.strength, -4);

        // Phase 2 Execute spam rotation: next turn is Execute (Java move id 3).
        champ.roll_intent(80, &mut rng);
        assert_eq!(champ.move_idx, CHAMP_EXECUTE, "Should execute Execute");
        assert_eq!(champ.intent, Intent::Attack);
        assert_eq!(champ.intent_damage, 10);
        assert_eq!(champ.intent_hits, 2);

        // Next move: utility move (the source only forces Execute while neither of
        // the last two moves was one).
        champ.roll_intent(80, &mut rng);
        assert_ne!(champ.move_idx, CHAMP_EXECUTE, "Should alternate to a utility move");

        // One more utility move: lastMoveBefore(EXECUTE) is still fresh, so the
        // source does NOT force Execute yet.
        champ.roll_intent(80, &mut rng);
        assert_ne!(champ.move_idx, CHAMP_EXECUTE, "Second utility move follows an Execute");

        // Two moves later the Execute guard clears and Execute returns.
        champ.roll_intent(80, &mut rng);
        assert_eq!(champ.move_idx, CHAMP_EXECUTE, "Execute returns after two utility moves");
        assert_eq!(champ.intent, Intent::Attack);
    }

    /// Champ.java getMove(num) at ascension 0: Defensive Stance (num <= 15, at
    /// most forgeThreshold times), Gloat (num <= 30), Face Slap (num <= 55),
    /// Heavy Slash — and Heavy Slash can NEVER repeat back to back.
    /// TheCollector.java:182 gates Revive on `num <= 25 && isMinionDead() && !lastMove(5)`.
    /// The engine used to telegraph a Revive without rewriting move_idx, so every
    /// later roll took the same branch and the Collector never attacked again --
    /// the sim encounter became free once one TorchHead died. Pin the one-shot
    /// behaviour: a Revive must clear itself so the next roll is a normal attack.
    #[test]
    fn test_collector_revive_is_one_shot_not_a_permanent_lock() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let mut c = Monster::new("TheCollector", 1.0, &mut rng);
        // Move past the spawn turn (turn 0 -> Spawn).
        c.roll_intent(80, &mut rng);
        assert_eq!(c.move_idx, 1, "turn 0 is the spawn turn");

        // Arm the Revive exactly the way game.rs does when a TorchHead died.
        for seed in 0..8u64 {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let mut c = Monster::new("TheCollector", 1.0, &mut rng);
            c.roll_intent(80, &mut rng);            // spawn
            c.turn = 5;                             // past the Mega Debuff turn
            c.move_idx = 5;                         // game.rs armed a Revive

            let mut saw_revive = false;
            let mut revive_intents = 0usize;
            let mut attacking_after = false;
            let mut prev_was_revive = false;
            for _ in 0..12 {
                c.roll_intent(80, &mut rng);
                // Classify POSITIONALLY, never from move_idx: a test that reads the
                // sentinel it is meant to be checking passes vacuously when the
                // sentinel stops being set (verified by mutation).
                let is_revive = c.intent == Intent::Unknown && c.intent_damage == 0;
                let is_fireball = c.intent == Intent::Attack;
                if is_revive {
                    revive_intents += 1;
                    saw_revive = true;
                    if prev_was_revive {
                        panic!("Revive repeated on consecutive turns (seed {seed})");
                    }
                }
                if prev_was_revive && (is_fireball || c.intent == Intent::Buff) {
                    attacking_after = true;
                }
                prev_was_revive = is_revive;
            }
            if saw_revive {
                assert!(attacking_after,
                    "after a Revive the Collector must return to attacking/buffing (seed {seed}); revive telegraphs seen: {revive_intents}");
                // A Revive is at most one turn in three here; a permanent lock
                // would produce >= 12.
                assert!(revive_intents <= 4,
                    "Revive telegraphed {revive_intents}/12 turns -- looks like the old permanent lock (seed {seed})");
            }
        }
    }

    #[test]
    fn test_champ_forge_gloat_and_no_consecutive_heavy_slash() {
        let mut any_forge = false;
        let mut any_gloat = false;
        let mut any_stance_buff = false;
        let mut any_slash = false;
        for seed in 0..200u64 {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let mut champ = Monster::new("Champ", 1.0, &mut rng);
            let mut forges = 0;
            let mut prev_move = champ.move_idx;
            // Hold the Champ above half HP so the whole run stays in phase 1.
            for _ in 0..30 {
                champ.current_hp = champ.max_hp;
                champ.roll_intent(80, &mut rng);
                match champ.move_idx {
                    CHAMP_DEFENSIVE_STANCE => {
                        forges += 1;
                        any_stance_buff = true;
                        assert_eq!(champ.intent, Intent::Buff, "Defensive Stance is a buff turn");
                        assert_eq!(champ.intent_damage, 0, "Defensive Stance deals no damage");
                        assert_eq!(champ.intent_block, 15, "Defensive Stance grants 15 block");
                    }
                    CHAMP_GLOAT => any_gloat = true,
                    CHAMP_HEAVY_SLASH => {
                        any_slash = true;
                        assert_ne!(prev_move, CHAMP_HEAVY_SLASH,
                            "Champ must never roll two Heavy Slashes in a row (seed {})", seed);
                    }
                    _ => {}
                }
                prev_move = champ.move_idx;
            }
            assert!(forges <= champ.forge_threshold,
                "forgeTimes may never exceed forgeThreshold (seed {})", seed);
            if forges == champ.forge_threshold {
                any_forge = true;
            }
        }
        assert_eq!(champ_forge_threshold(), 2, "forgeThreshold is 2 (Champ.java)");
        assert!(any_stance_buff, "Champ must be able to Defensive Stance");
        assert!(any_forge, "Champ must be able to reach the forge cap");
        assert!(any_gloat, "Champ must be able to Gloat");
        assert!(any_slash, "Champ must be able to Heavy Slash");
    }

    /// forgeThreshold of a freshly constructed Champ (Champ.java: 2).
    fn champ_forge_threshold() -> i32 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        Monster::new("Champ", 1.0, &mut rng).forge_threshold
    }

    #[test]
    fn test_bronze_automaton_and_orbs_stasis_and_death_return() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let orb = Monster::new("BronzeOrb", 1.0, &mut rng);
        assert!((52..=58).contains(&orb.current_hp));
        assert_eq!(orb.max_hp, orb.current_hp);

        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(
            deck,
            vec!["BronzeOrb".to_string(), "BronzeAutomaton".to_string(), "BronzeOrb".to_string()],
            1.0,
            42,
            vec![],
        );
        assert_eq!(game.monsters[1].artifact, 3, "Bronze Automaton starts with 3 Artifact (BronzeAutomaton.java:96)");
        game.player.draw_pile = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::DemonForm, false), // Rare Power (cost 3)
            Card::new(CardId::Defend_R, false),
        ].into();

        // Orb 1 performs Stasis (Turn 1/2):
        game.monsters[0].turn = 1;
        game.monsters[0].intent = Intent::Debuff;
        game.monsters[0].move_idx = AUTO_ORB_STASIS;

        // Orb 2 performs Support Beam (+12 Block to Automaton):
        game.monsters[2].turn = 1;
        game.monsters[2].intent = Intent::Defend;
        game.monsters[2].move_idx = AUTO_ORB_SUPPORT;

        game.run_monster_turn();

        // Automaton should have gained +12 block from Support Beam!
        assert!(game.monsters[1].block >= 12, "Automaton must receive block from Support Beam");

        // Orb 1 should have stolen the most expensive/rarest card (DemonForm) from draw pile
        assert!(game.monsters[0].stasis_card.is_some());
        let stolen = game.monsters[0].stasis_card.as_ref().unwrap();
        assert_eq!(stolen.id, CardId::DemonForm);
        assert!(!game.player.draw_pile.iter().any(|c| c.id == CardId::DemonForm));

        // When Orb 1 dies, stolen card must be returned to player hand!
        game.monsters[0].alive = false;
        game.monsters[0].current_hp = 0;
        game.check_game_over();
        assert!(game.monsters[0].stasis_card.is_none());
        assert!(game.player.hand.iter().any(|c| c.id == CardId::DemonForm), "Stolen card must return on death");

        // Automaton cycle (BronzeAutomaton.java getMove, not turn%5):
        //   own turn 1 = startup (spawn orbs), 2 = Flail, 3 = Boost, 4 = Flail,
        //   5 = Boost, 6 = HYPERBEAM, 7 = Stun, 8 = Flail, ...
        // i.e. HYPERBEAM is the 6th monster turn — the Automaton's 5th own turn
        // once the orbs' startup turn is excluded.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let auto = &mut game.monsters[1];
        auto.turn = 0;
        auto.roll_intent(80, &mut rng);
        assert_eq!(auto.intent, Intent::Unknown, "own turn 1 is the orbs' startup turn");
        assert_eq!(auto.move_idx, AUTO_SPAWN_ORBS);

        auto.turn = 1;
        auto.roll_intent(80, &mut rng);
        assert_eq!(auto.intent, Intent::Attack, "own turn 2 is Flail");
        assert_eq!(auto.intent_damage, 7);
        assert_eq!(auto.intent_hits, 2);
        assert_eq!(auto.move_idx, AUTO_FLAIL);

        auto.turn = 2;
        auto.roll_intent(80, &mut rng);
        assert_eq!(auto.intent, Intent::Buff, "own turn 3 is Boost");
        assert_eq!(auto.intent_block, 9);
        assert_eq!(auto.move_idx, AUTO_BOOST);

        auto.turn = 3;
        auto.roll_intent(80, &mut rng);
        assert_eq!(auto.intent, Intent::Attack, "own turn 4 is Flail again");
        assert_eq!(auto.intent_hits, 2);
        assert_eq!(auto.num_turns, 3);

        auto.turn = 4;
        auto.roll_intent(80, &mut rng);
        assert_eq!(auto.intent, Intent::Buff, "own turn 5 is the second Boost");
        assert_eq!(auto.num_turns, AUTO_BEAM_TURN);

        auto.turn = 5;
        auto.roll_intent(80, &mut rng);
        assert_eq!(auto.intent, Intent::Attack, "own turn 6 is HYPERBEAM");
        assert_eq!(auto.intent_damage, 45);
        assert_eq!(auto.move_idx, AUTO_HYPER_BEAM);

        auto.turn = 6;
        auto.roll_intent(80, &mut rng);
        assert_eq!(auto.intent, Intent::Stun, "own turn 7 is the post-beam Stun");
        assert_eq!(auto.move_idx, AUTO_STUNNED);

        auto.turn = 7;
        auto.roll_intent(80, &mut rng);
        assert_eq!(auto.intent, Intent::Attack, "own turn 8 resumes with Flail");
        assert_ne!(auto.intent, Intent::Stun, "Turn 8 must NOT be Stun");
    }

    #[test]
    fn test_collector_spawn_slot_parity() {
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(deck, vec!["TheCollector".to_string()], 1.0, 42, vec![]);
        assert_eq!(game.monsters.len(), 1);
        assert_eq!(game.monsters[0].name, "TheCollector");

        // End Turn 1 -> Collector executes initialSpawn
        game.run_monster_turn();
        assert_eq!(game.monsters.len(), 3);
        assert_eq!(game.monsters[0].name, "TorchHead", "Slot 0 must be TorchHead matching drawX");
        assert_eq!(game.monsters[1].name, "TorchHead", "Slot 1 must be TorchHead matching drawX");
        assert_eq!(game.monsters[2].name, "TheCollector", "Slot 2 must be TheCollector matching drawX");
    }

    #[test]
    fn test_automaton_spawn_slot_parity() {
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(deck, vec!["BronzeAutomaton".to_string()], 1.0, 42, vec![]);
        assert_eq!(game.monsters.len(), 1);
        assert_eq!(game.monsters[0].name, "BronzeAutomaton");

        // End Turn 1 -> Automaton executes spawn orbs
        game.run_monster_turn();
        assert_eq!(game.monsters.len(), 3);
        assert_eq!(game.monsters[0].name, "BronzeOrb", "Slot 0 must be BronzeOrb (-300.0f)");
        assert_eq!(game.monsters[1].name, "BronzeAutomaton", "Slot 1 must be BronzeAutomaton (middle)");
        assert_eq!(game.monsters[2].name, "BronzeOrb", "Slot 2 must be BronzeOrb (200.0f)");
    }

    #[test]
    fn test_awakened_one_rebirth_clears_poison() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut ao = Monster::new("AwakenedOne", 1.0, &mut rng);
        ao.poison = 25;
        ao.vulnerable = 3;
        ao.weak = 2;

        ao.take_damage(350);
        assert!(!ao.alive);
        assert!(ao.half_dead);
        assert_eq!(ao.current_hp, 0);
        assert_eq!(ao.poison, 0, "Awakened One rebirth must clear poison");
        assert_eq!(ao.vulnerable, 0, "Awakened One rebirth must clear vulnerable");
        assert_eq!(ao.weak, 0, "Awakened One rebirth must clear weak");
    }

    #[test]
    fn test_time_eater_time_warp_clears_energy() {
        let deck = vec![Card::new(CardId::Defend_R, false); 30];
        let mut game = Game::new(deck, vec!["TimeEater".to_string()], 1.0, 42, vec![]);
        game.player.energy = 20;
        game.player.hand = vec![Card::new(CardId::Defend_R, false); 15].into();

        for _ in 0..11 {
            game.apply_action(0);
        }
        assert_eq!(game.time_warp_count, 11);

        // 12th card triggers Time Warp
        game.apply_action(0);
        assert_eq!(game.time_warp_count, 0);
        assert_eq!(game.monsters[0].strength, 2);
        // Player's energy should be reset to standard turn energy (3) after forced end turn, NOT 20
        assert_eq!(game.player.energy, 3);
    }

    #[test]
    fn test_darklings_resurrection_cycle() {
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(
            deck,
            vec!["Darkling".to_string(), "Darkling".to_string(), "Darkling".to_string()],
            1.0,
            42,
            vec![],
        );
        assert_eq!(game.monsters.len(), 3);
        let max_hp = game.monsters[0].max_hp;

        // Kill Darkling 0:
        game.monsters[0].take_damage(100);
        assert!(!game.monsters[0].alive);
        assert!(game.monsters[0].half_dead);
        assert_eq!(game.monsters[0].reincarnation_turns, 2);
        game.check_game_over();
        assert!(!game.victory, "Victory must not trigger while other Darklings live");

        // Turn 1 monster phase: decrements to 1, still half-dead
        game.run_monster_turn();
        assert!(!game.monsters[0].alive, "Darkling must still be dead after 1 turn");
        assert!(game.monsters[0].half_dead);

        // Turn 2 monster phase: revives at 50% HP
        game.run_monster_turn();
        assert!(game.monsters[0].alive, "Darkling must revive after 2 turns");
        assert!(!game.monsters[0].half_dead);
        assert_eq!(game.monsters[0].current_hp, max_hp / 2);

        // Kill all 3 Darklings in same round:
        game.monsters[0].take_damage(100);
        game.monsters[1].take_damage(100);
        game.monsters[2].take_damage(100);
        game.check_game_over();
        assert!(game.victory, "Victory must trigger when all 3 Darklings are dead simultaneously");
    }

    #[test]
    fn test_transient_damage_scaling_shifting_and_fading() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut tr = Monster::new("Transient", 1.0, &mut rng);

        // Damage formula: 30 + turn * 10
        tr.turn = 0;
        tr.roll_intent(80, &mut rng);
        assert_eq!(tr.intent_damage, 30);

        tr.turn = 1;
        tr.roll_intent(80, &mut rng);
        assert_eq!(tr.intent_damage, 40);

        tr.turn = 2;
        tr.roll_intent(80, &mut rng);
        assert_eq!(tr.intent_damage, 50);

        tr.turn = 3;
        tr.roll_intent(80, &mut rng);
        assert_eq!(tr.intent_damage, 60);

        tr.turn = 4;
        tr.roll_intent(80, &mut rng);
        assert_eq!(tr.intent_damage, 70);

        // Shifting: unblocked damage reduces strength (without roll_intent clobbering it)
        tr.take_damage(25);
        assert_eq!(tr.strength, -25);
        assert_eq!(tr.shackled, 25);

        // Strength restores at end of enemy turn inside Game (Shackled cleanup), and Fading counts down 5 -> 0
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(deck, vec!["Transient".to_string()], 1.0, 42, vec![]);
        game.monsters[0].take_damage(25);
        assert_eq!(game.monsters[0].strength, -25);
        game.run_monster_turn();
        assert_eq!(game.monsters[0].strength, 0, "Shifting must restore Strength at end of enemy turn");

        game.monsters[0].fading = 1;
        game.run_monster_turn();
        game.check_game_over();
        assert!(!game.monsters[0].alive);
        assert!(game.victory, "Transient fading awards combat victory");
    }

    #[test]
    fn test_giant_head_slow_and_fungi_beast_spore_cloud() {
        // Slow: +10% damage per card played this turn
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(deck, vec!["GiantHead".to_string()], 1.0, 42, vec![]);
        game.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
        game.player.energy = 10;

        let hp_before = game.monsters[0].current_hp;
        // 0 cards played before this: Strike deals 6 base dmg (cards_played_this_turn incremented to 1 during play -> 6 * 1.10 = 6)
        game.apply_action(0);
        let dmg_dealt = hp_before - game.monsters[0].current_hp;
        assert_eq!(dmg_dealt, 6);

        // Set cards_played_this_turn to 10: slow_mult = 1.0 + 10 * 0.10 = 2.0x!
        game.player.cards_played_this_turn = 10;
        game.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
        let hp_before2 = game.monsters[0].current_hp;
        game.apply_action(0);
        let dmg_dealt2 = hp_before2 - game.monsters[0].current_hp;
        // Strike base 6 * 2.0 = 12 damage!
        assert!(dmg_dealt2 >= 12, "Slow must increase damage dealt by 10% per card played");

        // Fungi Beast Spore Cloud: 2 Vulnerable to player on death
        let deck2 = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game2 = Game::new(deck2, vec!["FungiBeast".to_string()], 1.0, 42, vec![]);
        assert_eq!(game2.player.vulnerable, 0);
        assert_eq!(game2.monsters[0].spore_cloud, 2);

        game2.monsters[0].take_damage(50);
        game2.check_game_over();
        assert_eq!(game2.player.vulnerable, 2, "Fungi Beast on death applies 2 Vulnerable to player");
    }

    /// fidelity25: the turn-0 intent is now drawn from the CALLER's game RNG, so
    /// the old companion test `turn_zero_intent_gap_is_documented_not_hidden`
    /// (which pinned "every battle opens the same way" as a documented gap) no
    /// longer describes correct behaviour. This is its replacement, and it
    /// asserts the exact inverse of the old invariant:
    ///   * a randomized monster (Champ) opens DIFFERENTLY for different
    ///     construction seeds, because the battle seed drives the roll;
    ///   * a deterministic monster (BronzeAutomaton) opens the SAME way whatever
    ///     the RNG returns, because its real `getMove` ignores the `num` roll.
    /// Together these are the "no whitelist needed" property: same single change,
    /// both halves of the census doc hold.
    #[test]
    fn turn_zero_intent_consumes_the_game_rng() {
        let mut seen_champ: Vec<String> = Vec::new();
        for seed in 0..64u64 {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let champ = Monster::new("Champ", 1.0, &mut rng);
            let tag = format!("{:?}", champ.intent);
            if !seen_champ.contains(&tag) {
                seen_champ.push(tag);
            }
        }
        assert!(
            seen_champ.len() >= 3,
            "Champ's opening must vary with the game seed (fidelity25): saw only {:?}",
            seen_champ
        );

        // Deterministic monsters must NOT start varying just because the RNG does.
        for name in ["BronzeAutomaton", "Hexaghost", "TheCollector", "BookOfStabbing", "Deca"] {
            let mut seen: Vec<String> = Vec::new();
            for seed in 0..64u64 {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
                let m = Monster::new(name, 1.0, &mut rng);
                let tag = format!("{:?}", m.intent);
                if !seen.contains(&tag) {
                    seen.push(tag);
                }
            }
            assert_eq!(
                seen.len(),
                1,
                "{} is DETERMINISTIC in the census: its roll_intent ignores `num`, so the \
                 opening must not vary with the seed (saw {:?})",
                name,
                seen
            );
        }
        // The Automaton's real opening is SPAWN_ORBS in 105/105 mined battles,
        // so a non-attack, non-buff/debuff telegraph is the faithful one.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        let auto = Monster::new("BronzeAutomaton", 1.0, &mut rng);
        assert_ne!(auto.intent, Intent::Attack,
            "Automaton must open on the orbs' startup turn, not an attack");
    }

    /// Turn-1 telegraph census alignment (docs/REAL_TURN1_CENSUS.md).
    ///
    /// fidelity25 acceptance test for the `Monster::new` seed fix. For a curated
    /// monster list it samples `battles` real `Game::new` battles (one per seed,
    /// driven exactly like `tools/monster_move_regression.py`'s sim side) and
    /// checks the FIRST telegraphed intent class against the census:
    ///
    ///   * DETERMINISTIC monsters MUST stay single-valued — the observed class
    ///     set has size exactly 1 — and that class must be the census's class.
    ///     "All monsters changed" would be a NEW bias, not a fix, so this half is
    ///     the guard against over-correcting.
    ///   * RANDOMIZED monsters MUST vary: Champ is asserted to reach at least
    ///     three distinct classes. This is the half that fails when the roll
    ///     still comes from a fixed seed.
    ///
    /// Classification mirrors `intent_class_from_obs` in
    /// `tools/monster_move_regression.py`: the intent flags of obs dims
    /// 47/48/49 plus block (dim 43) to separate DEFEND_BUFF from BUFF. Note
    /// that at battle start no monster has gained its block yet, so the Champ's
    /// Defensive Stance lands in BUFF, matching the census.
    ///
    /// Sample sizes are deliberately small: these are ~50 ns per battle, so the
    /// whole survey costs a few milliseconds and the suite stays fast.
    fn turn_one_sample(name: &str, battles: usize) -> Vec<(&'static str, usize)> {
        let deck = vec![Card::new(CardId::Strike_R, false); 5]
            .into_iter()
            .chain(vec![Card::new(CardId::Defend_R, false); 4])
            .chain(vec![Card::new(CardId::Bash, false)])
            .collect::<Vec<_>>();
        let mut counts: std::collections::HashMap<&'static str, usize> = std::collections::HashMap::new();
        for b in 0..battles {
            let game = Game::new(
                deck.clone(),
                vec![name.to_string()],
                1.0,
                (b as u64) * 97 + 13,
                vec![],
            );
            *counts.entry(turn_one_intent_class(&game)).or_insert(0) += 1;
        }
        let mut v: Vec<_> = counts.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        v
    }

    /// obs-dims 47/48/49 (+43 for DEFEND_BUFF) classifier, verbatim port of
    /// `tools/monster_move_regression.py::intent_class_from_obs`.
    /// obs-dims 47/48/49 (+43 for DEFEND_BUFF) classifier, verbatim port of
    /// `tools/monster_move_regression.py::intent_class_from_obs`.
    fn intent_class(m: &Monster) -> &'static str {
        if !m.alive {
            return "DEAD";
        }
        let is_atk = matches!(
            m.intent,
            Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff
        );
        let dmg = if is_atk { (m.intent_damage + m.strength).max(0) } else { 0 };
        let atk = dmg > 0;
        let buff = matches!(m.intent, Intent::Buff | Intent::AttackBuff);
        let debuff = matches!(m.intent, Intent::Debuff | Intent::AttackDebuff);
        match (atk, buff, debuff) {
            (true, true, _) => "ATTACK_BUFF",
            (true, _, true) => "ATTACK_DEBUFF",
            (true, _, _) => "ATTACK",
            (false, true, _) => {
                if m.block > 0 {
                    "DEFEND_BUFF"
                } else {
                    "BUFF"
                }
            }
            (false, _, true) => "DEBUFF",
            _ => "PASSIVE",
        }
    }

    fn turn_one_intent_class(game: &Game) -> &'static str {
        intent_class(&game.monsters[0])
    }

    /// One row of the turn-1 census survey.
    struct CensusCase {
        /// engine monster name (the census's "FuzzyLouse*" are "Louse*" here)
        name: &'static str,
        /// class asserted over `battles` samples
        expected: &'static str,
        /// the row as written in docs/REAL_TURN1_CENSUS.md
        census_row: &'static str,
        /// why the asserted class is what it is, whenever it is not simply the
        /// census row's top class
        note: &'static str,
    }

    #[test]
    fn turn_one_census_alignment() {
        const DETERMINISTIC_N: usize = 300;
        // Criterion 1: every one of these MUST stay single-valued and equal the
        // census value. `expected` == the census row's top class for every monster
        // except the two rows flagged in `note`.
        const DETERMINISTIC: &[CensusCase] = &[
            CensusCase { name: "Hexaghost", expected: "PASSIVE", census_row: "PASSIVE 100%", note: "" },
            CensusCase { name: "BronzeAutomaton", expected: "PASSIVE", census_row: "PASSIVE 100%", note: "startup (spawn orbs) turn" },
            CensusCase { name: "TheCollector", expected: "PASSIVE", census_row: "PASSIVE 100%", note: "spawn turn" },
            CensusCase { name: "BookOfStabbing", expected: "ATTACK", census_row: "ATTACK 100%", note: "" },
            CensusCase { name: "Deca", expected: "ATTACK_DEBUFF", census_row: "ATTACK_DEBUFF 100%", note: "" },
            // Donu: the doc row carried Deca's distribution by mistake. Donu.java:63
            // sets isAttacking = false, so its turn-1 getMove can only be Circle of
            // Protection (BUFF). Re-derived from the dumps: BUFF 135/135.
            CensusCase { name: "Donu", expected: "BUFF", census_row: "BUFF 100% (doc row was Deca's)", note: "Circle of Protection" },
            CensusCase { name: "SlimeBoss", expected: "DEBUFF", census_row: "DEBUFF 98%", note: "Goop Spray" },
            // Sentry_Left is slot 0 -> even -> Bolt (DEBUFF) on turn 1, per
            // Sentry.java:129 lastIndexOf(this) % 2. The doc's aggregate "DEBUFF 99%"
            // was wrong (real aggregate is DEBUFF 68% / ATTACK 31%, a slot mixture) AND
            // the engine's parity used to be inverted.
            CensusCase { name: "Sentry_Left", expected: "DEBUFF", census_row: "DEBUFF (slot 0, even -> Bolt)", note: "" },
            CensusCase { name: "Sentry_Mid", expected: "ATTACK", census_row: "ATTACK (slot 1, odd -> Beam)", note: "" },
            CensusCase { name: "Sentry_Right", expected: "DEBUFF", census_row: "DEBUFF (slot 2, even -> Bolt)", note: "" },
            CensusCase { name: "GremlinNob", expected: "BUFF", census_row: "BUFF 93%", note: "Bellow" },
            CensusCase { name: "Lagavulin", expected: "PASSIVE", census_row: "PASSIVE 96%", note: "Sleep" },
            CensusCase { name: "Snecko", expected: "DEBUFF", census_row: "DEBUFF 98%", note: "" },
            CensusCase { name: "Cultist", expected: "BUFF", census_row: "BUFF 92%", note: "Incantation" },
            CensusCase { name: "TheGuardian", expected: "PASSIVE", census_row: "PASSIVE 91%", note: "Charge Up" },
            // --- move-table audit 2026-10-02 (reptomancer/looter/mugger/spikeslime) ---
            // These four were single-valued in the census but single-valued INCORRECTLY:
            // the engine's `turn % N` arms happened to pick one class for turn 0 while
            // the source opens on a different one. All four are now faithful.
            CensusCase { name: "Reptomancer", expected: "PASSIVE", census_row: "PASSIVE 100%", note: "Reptomancer.java:162-165 firstMove -> SPAWN_DAGGER (Intent.UNKNOWN); the engine used to open on Snake Strike" },
            CensusCase { name: "Looter", expected: "ATTACK", census_row: "ATTACK 98%", note: "Looter.java:187-189 getMove is a constant Mug (10)" },
            CensusCase { name: "Mugger", expected: "ATTACK", census_row: "ATTACK 95%", note: "Mugger.java:178-180 getMove is a constant Mug (10 at A0)" },
            CensusCase { name: "SpikeSlime_S", expected: "ATTACK", census_row: "ATTACK 90%", note: "SpikeSlime_S.java:68-71 getMove is an unconditional Tackle (5)" },
        ];
        for c in DETERMINISTIC {
            let dist = turn_one_sample(c.name, DETERMINISTIC_N);
            assert_eq!(
                dist.len(),
                1,
                "{} is DETERMINISTIC in the census ({}): the engine's roll_intent for it \
                 ignores the `num` roll, so every battle must open on the same class — \
                 saw {:?}",
                c.name,
                c.census_row,
                dist
            );
            assert_eq!(
                dist[0].0,
                c.expected,
                "{} must open on {} (census row: {}) {}",
                c.name,
                c.expected,
                c.census_row,
                c.note
            );
        }

        // Criterion 2: Champ is the randomized heavy-hitter. Its real opening is
        // ATTACK 55% / BUFF 22% / ATTACK_DEBUFF 22% / PASSIVE 1% (n=380), so at
        // least three classes must show up; a fixed seed would give exactly one.
        let champ = turn_one_sample("Champ", 400);
        assert!(
            champ.len() >= 3,
            "Champ opens ATTACK/ATTACK_DEBUFF/BUFF in the real game: the turn-1 roll must \
             vary per battle, saw only {:?}",
            champ
        );
        assert!(
            champ.iter().any(|(k, _)| *k == "ATTACK")
                && champ.iter().any(|(k, _)| *k == "ATTACK_DEBUFF")
                && champ.iter().any(|(k, _)| *k == "BUFF"),
            "Champ's three move classes must all be reachable: {:?}",
            champ
        );

        // A second randomized monster as a cheap canary for the same property.
        let byrd = turn_one_sample("Byrd", 400);
        assert!(
            byrd.len() >= 2,
            "Byrd opens Peck/Caw at random in the real game (ATTACK 55% / BUFF 35%): \
             saw only {:?}",
            byrd
        );
    }
    // =====================================================================
    // Move-table audit 2026-10-02 — `getMove` de-`turn % N`-ification.
    //
    // Every test below follows the same shape (acceptance protocol):
    //   1. the real turn-1 telegraph census (docs/REAL_TURN1_CENSUS.md,
    //      cross-checked against _sts_instances/p*/obsdump.jsonl) with a
    //      +/- 8pp tolerance per class;
    //   2. the specific A0 constants the rewrite touched (damage / hits / block);
    //   3. the source's anti-repeat / latch invariants, asserted structurally on
    //      long move chains (not just in distribution).
    // The census numbers were re-derived from the dumps by class, and where the
    // doc's flag-based rows under-report (a known mod timing artifact — see
    // tools/intent_flag_census.py, which measures exactly this), the reference
    // numbers here merge the flag-stripped records back into their LIVE intent,
    // so e.g. Nemesis's "ATTACK 53% / DEBUFF 25% / PASSIVE 21%" row becomes
    // ATTACK 64.8% / DEBUFF 35.2% (n=71).
    // =====================================================================

    /// Deterministic per-battle seed (same LCG constants the census sampler
    /// uses), so every run samples the same battles.
    fn battle_seed(b: u64) -> u64 {
        b.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)
    }

    /// Replicates the engine's own battle loop for ONE monster, exactly:
    /// `Monster::new` performs the turn-0 roll (`Monster::new` -> `roll_intent`,
    /// monster.rs), and that roll IS the real game's turn-1 telegraph — the intent
    /// the player sees before their first action. game.rs then advances one roll
    /// per player turn (`m.turn += 1; m.roll_intent(...)`, game.rs:2627-2628), so
    /// chain[k] is the telegraph of real turn k+1.
    ///
    /// HARNESS FIX (why this used to be off by one): the previous version threw
    /// the `Monster::new` roll away and started the chain at the loop's first
    /// re-roll, so chain[0] was the SECOND telegraph (real turn 2) while every
    /// caller read index 0 as turn 1. For monsters whose arm re-asserts their
    /// firstMove on `turn == 0` (JawWorm, WrithingMass, Nemesis, Reptomancer)
    /// the discarded roll was recomputed from the same branch and the bug hid;
    /// for monsters with no `turn == 0` gate (Spiker, FungiBeast, AcidSlime_M/_L,
    /// Looter/Mugger) chain[0] silently became the turn-2 distribution while
    /// being compared against the turn-1 census row. That is what made
    /// `fungibeast_bite_sixty_grow_forty`, `acidslime_ml_table_and_constants`,
    /// `looters_mug_twice_then_smoke_bomb_or_lunge` and `spiker_*` fail against
    /// a move table that was itself (mostly) correct.
    ///
    /// game.rs's takeTurn execution hooks are NOT run; the tests that need one
    /// (Spiker's `++thornsCount`) re-apply it inline with the game.rs line number.
    fn sampled_move_chains(name: &str, battles: usize, turns: usize) -> Vec<Vec<Monster>> {
        (0..battles)
            .map(|b| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(battle_seed(b as u64));
                // Turn 1: the construction roll (this is the real turn-1 telegraph).
                let mut m = Monster::new(name, 1.0, &mut rng);
                let mut chain = Vec::with_capacity(turns);
                chain.push(m.clone());
                // Turns 2..=turns: one `turn += 1` + one roll each, mirroring the
                // end of every player turn in game.rs.
                for t in 1..turns {
                    if m.name == "WrithingMass" && m.move_idx == 4 {
                        m.charge_count = 1;
                    }
                    m.turn = t as i32;
                    m.roll_intent(60, &mut rng);
                    chain.push(m.clone());
                }
                chain
            })
            .collect()
    }

    /// Class histogram over every telegraphed move in every chain.
    fn chain_class_dist(chains: &[Vec<Monster>]) -> Vec<(&'static str, usize)> {
        let mut counts: std::collections::HashMap<&'static str, usize> = std::collections::HashMap::new();
        for ch in chains {
            for m in ch {
                *counts.entry(intent_class(m)).or_insert(0) += 1;
            }
        }
        let mut v: Vec<_> = counts.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        v
    }

    /// Class histogram of the turn-`k` telegraph only (k = 0 is turn 1).
    fn turn_class_dist(chains: &[Vec<Monster>], k: usize) -> Vec<(&'static str, usize)> {
        let mut counts: std::collections::HashMap<&'static str, usize> = std::collections::HashMap::new();
        for ch in chains {
            if let Some(m) = ch.get(k) {
                *counts.entry(intent_class(m)).or_insert(0) += 1;
            }
        }
        let mut v: Vec<_> = counts.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        v
    }

    fn class_share(dist: &[(&'static str, usize)], want: &str) -> f64 {
        let total: usize = dist.iter().map(|(_, n)| *n).sum();
        let got = dist.iter().find(|(k, _)| *k == want).map(|(_, n)| *n).unwrap_or(0);
        if total == 0 {
            0.0
        } else {
            100.0 * got as f64 / total as f64
        }
    }

    /// Asserts every `(class, expected %)` entry is within `tol_pp`.
    fn assert_share(ctx: &str, dist: &[(&'static str, usize)], want: &[(&str, f64)], tol_pp: f64) {
        for (cls, want) in want {
            let got = class_share(dist, cls);
            assert!(
                (got - *want).abs() <= tol_pp,
                "{}: {} = {:.1}pp, expected {:.1}pp +/- {tol_pp}pp (dist={:?})",
                ctx,
                cls,
                got,
                want,
                dist
            );
        }
    }

    /// Share of all telegraphed turns whose `move_idx` is `want`.
    ///
    /// The obs-derived classifier (`intent_class`) folds `Intent::AttackDefend`
    /// into ATTACK, so a class-level comparison cannot tell Thrash from Chomp.
    /// `move_idx` is the engine's own (== the Java move byte), so this recovers the
    /// per-move split WITHOUT claiming the obs can see it: the real census's
    /// ATTACK / ATTACK_DEFEND / DEFEND_BUFF rows map 1:1 onto the move bytes the
    /// constants loop below pins. Tests that merge classes use this to keep the
    /// merged share AND the unmerged sub-shares under one assertion set, so the
    /// merged test can still fail on a move-table swap.
    fn move_share(chains: &[Vec<Monster>], want: u8) -> f64 {
        let total: usize = chains.iter().map(|c| c.len()).sum();
        let got: usize = chains.iter().flatten().filter(|m| m.move_idx == want).count();
        if total == 0 {
            0.0
        } else {
            100.0 * got as f64 / total as f64
        }
    }

    // ---------------------------------------------------------------------
    // JawWorm (B6-5)
    // ---------------------------------------------------------------------

    /// JawWorm.java:141-177 at A0. Turn 1 is always Chomp (firstMove), then the
    /// `num` roll with its three anti-repeat re-splits. Real stationary split
    /// (from the dumps, live intents): Chomp ~24% / Thrash ~40% / Bellow ~36%.
    /// Real turn-1 census (n=2775) is ATTACK 91% + DEFEND_BUFF 7%: the 13% that
    /// is NOT Chomp comes entirely from the `JawWorm(x, y, true)` hard-mode
    /// variant used by the harness's 3-JawWorm floor (JawWorm.java:68-73 sets
    /// firstMove = false when hard), which is not a standard Act-1 encounter;
    /// the census row for the pool's single JawWorm is ATTACK 100%.
    #[test]
    fn jawworm_first_move_then_num_table() {
        // Turn 1: always Chomp 11 (JawWorm.java:143-145).
        let chains = sampled_move_chains("JawWorm", 600, 10);
        let t1 = turn_class_dist(&chains, 0);
        assert_eq!(t1.len(), 1, "firstMove -> Chomp is unconditional: {:?}", t1);
        assert_eq!(t1[0].0, "ATTACK");
        for m in chains.iter().map(|c| &c[0]) {
            assert_eq!(m.intent, Intent::Attack);
            assert_eq!(m.intent_damage, 11, "CHOMP_DMG = 11 at A0");
            assert_eq!(m.intent_hits, 1);
            assert_eq!(m.move_idx, 1, "CHOMP is byte 1");
        }
        // Turns 2..10: the num table. Chomp 25 / Thrash 30 / Bellow 45 plus the
        // re-splits, which pushes Bellow up to the observed ~36% DEFEND_BUFF.
        //
        // CLASSIFICATION CHANGE (documented per the merge protocol): the battle
        // obs encodes an intent with three flag dims — dim 47 "intent damage > 0",
        // dim 48 Buff, dim 49 Debuff (game.rs encode_state, obs[monster_offset+47..50]).
        // `Intent::AttackDefend` lights ONLY dim 47, exactly like `Intent::Attack`,
        // because neither the Block nor the strength component is encoded. So
        // Thrash (7 dmg + 5 Block) is NOT separable from Chomp (11 dmg) in anything
        // the model observes, and a sim classifier that mirrors the obs
        // (`intent_class`) necessarily reports both as ATTACK. The real reference
        // below is the LIVE-intent census from the same dumps, merged the same way:
        // ATTACK_DEFEND (Thrash) 36.4 + ATTACK (Chomp) 30.7 = 67.1 "ATTACK", and
        // BUFF (Bellow) stays 32.9. Comparing the unmerged 36.4 against a classifier
        // that physically cannot emit ATTACK_DEFEND could never pass.
        //
        // The merged assertion alone cannot tell Thrash from Chomp, so the
        // unmerged sub-shares are re-pinned by `move_idx` (the engine's move byte,
        // 1 = Chomp / 2 = Bellow / 3 = Thrash) immediately below. A Chomp/Thrash
        // swap therefore still fails this test.
        let dist = chain_class_dist(&chains);
        assert_share(
            "JawWorm t1..t10 (obs-merged)",
            &dist,
            &[
                ("ATTACK", 36.4 + 30.7), // Thrash (ATTACK_DEFEND) + Chomp (ATTACK)
                ("BUFF", 32.9),          // Bellow: Java DEFEND_BUFF, block not yet gained at telegraph time
            ],
            8.0,
        );
        for (mv, want, what) in [
            (1u8, 30.7f64, "Chomp 11"),
            (2u8, 32.9, "Bellow +3 Str / +6 Block"),
            (3u8, 36.4, "Thrash 7 + 5 Block"),
        ] {
            let got = move_share(&chains, mv);
            assert!(
                (got - want).abs() <= 8.0,
                "JawWorm t1..t10: move_idx {mv} ({what}) = {got:.1}pp, expected {want:.1}pp +/- 8pp"
            );
        }
        // Constants.
        for ch in &chains {
            for m in ch {
                match m.move_idx {
                    1 => assert_eq!((m.intent_damage, m.intent_hits, m.intent_block), (11, 1, 0)),
                    2 => assert_eq!((m.intent_damage, m.intent_block), (0, 6), "BELLOW_STR 3 / BELLOW_BLOCK 6"),
                    _ => assert_eq!((m.intent_damage, m.intent_hits, m.intent_block), (7, 1, 5), "THRASH_DMG 7 / THRASH_BLOCK 5"),
                }
            }
        }
        // Structural: no three Thrash in a row (lastTwoMoves(3)) and no two Chomp
        // in a row without a re-split (lastMove(1) diverts to Bellow/Thrash).
        for ch in &chains {
            for w in ch.windows(3) {
                assert!(
                    !(w[0].move_idx == 3 && w[1].move_idx == 3 && w[2].move_idx == 3),
                    "JawWorm.java:159 lastTwoMoves(THRASH) forbids three Thrash in a row"
                );
            }
        }
    }

    // ---------------------------------------------------------------------
    // Reptomancer (B5-1)
    // ---------------------------------------------------------------------

    /// Reptomancer.java:160-188 at A0. Turn 1 is always the summon
    /// (Intent.UNKNOWN); from turn 2 the table is Big Bite 30 / Snake Strike
    /// 13x2 / Summon at ~1/3 each (with the marginal `!lastMove` / `!lastTwoMoves`
    /// guards). The engine's `turn % 2` arm never produced Big Bite at all and
    /// opened on Snake Strike, so the summon never happened on turn 1.
    #[test]
    fn reptomancer_opens_on_spawn_then_rolls_the_num_table() {
        for seed in 0..300u64 {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(battle_seed(seed));
            let m = Monster::new("Reptomancer", 1.0, &mut rng);
            assert_eq!(m.intent, Intent::Unknown, "Reptomancer.java:164 firstMove -> SPAWN_DAGGER, Intent.UNKNOWN");
            assert_eq!(m.intent_damage, 0);
            assert_eq!(m.intent_hits, 0);
            assert_eq!(m.move_idx, 2, "SPAWN_DAGGER is byte 2");
        }

        let chains = sampled_move_chains("Reptomancer", 600, 10);
        let dist = chain_class_dist(&chains);
        // Live-intent all-turn census (n=386): UNKNOWN 44.8 / ATTACK_DEBUFF 30.1 /
        // ATTACK 25.1.
        assert_share(
            "Reptomancer t1..t10",
            &dist,
            &[("PASSIVE", 44.8), ("ATTACK_DEBUFF", 30.1), ("ATTACK", 25.1)],
            8.0,
        );
        // All three non-spawn classes must be reachable (Big Bite was NOT before).
        assert!(dist.iter().any(|(k, _)| *k == "ATTACK"), "Big Bite must exist: {:?}", dist);

        // Constants: Snake Strike 13 x 2 (damage.get(0)), Big Bite 30 (damage.get(1)).
        for ch in &chains {
            for m in ch.iter().skip(1) {
                match m.move_idx {
                    1 => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (13, 2, Intent::AttackDebuff)),
                    3 => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (30, 1, Intent::Attack)),
                    2 => assert_eq!(m.intent_damage, 0),
                    _ => panic!("Reptomancer only has move bytes 1..3, saw {}", m.move_idx),
                }
            }
        }
        // Structural: Snake Strike is guarded by !lastMove(1) and Big Bite by
        // !lastMove(3), so neither may repeat back to back; the spawn is guarded by
        // !lastTwoMoves(2), so THREE spawns in a row are impossible — but a second
        // spawn right after the opening one IS legal, because the source's
        // moveHistory holds a single entry until then.
        for ch in &chains {
            for w in ch.windows(2) {
                let (a, b) = (w[0].move_idx, w[1].move_idx);
                assert_ne!((a, b), (1, 1), "Reptomancer.java:168 !lastMove(SNAKE_STRIKE)");
                assert_ne!((a, b), (3, 3), "Reptomancer.java:183 !lastMove(BIG_BITE)");
            }
            for w in ch.windows(3) {
                assert!(
                    !(w[0].move_idx == 2 && w[1].move_idx == 2 && w[2].move_idx == 2),
                    "Reptomancer.java:174 lastTwoMoves(SPAWN_DAGGER) forbids three spawns"
                );
            }
        }
    }

    /// The old engine's Reptomancer test pinned `turn % 2` behaviour (turn 0 =
    /// Snake Strike, turn 1 = Buff). Rewritten against the source: turn 0 is the
    /// summon, and the dagger revive still happens — but note the FLAGGED gap
    /// that game.rs:2237 arms `reptomancer_summoned` on `m.intent == Intent::Buff`
    /// while the source (and the census) telegraph Intent::Unknown. Until that
    /// one-liner is switched to `m.intent == Intent::Unknown || m.move_idx == 2`
    /// (the same sentinel pattern GremlinLeader already uses), the summon is
    /// observable only through the telegraph below.
    #[test]
    fn test_reptomancer_summon_and_minion_death() {
        let deck = vec![Card::new(CardId::Strike_R, false); 30];
        let mut game = Game::new(
            deck,
            vec!["Reptomancer".to_string(), "Dagger".to_string(), "Dagger".to_string()],
            1.0,
            42,
            vec![],
        );
        assert_eq!(game.monsters.len(), 3);
        assert!(game.monsters[0].alive);
        assert!(game.monsters[1].alive);
        assert!(game.monsters[2].alive);

        // Turn 1: Reptomancer summons (Intent.UNKNOWN per Reptomancer.java:164).
        assert_eq!(game.monsters[0].intent, Intent::Unknown);
        assert_eq!(game.monsters[0].intent_damage, 0);
        assert_eq!(game.monsters[0].move_idx, 2, "SPAWN_DAGGER is byte 2");

        // Player kills dagger 1; the Reptomancer keeps fighting.
        game.player.block = 100;
        game.monsters[1].alive = false;
        game.monsters[1].current_hp = 0;
        game.run_monster_turn();

        // When Reptomancer dies, all remaining daggers suicide immediately
        // (Reptomancer.java:150-158).
        game.monsters[0].alive = false;
        game.monsters[0].current_hp = 0;
        game.check_game_over();

        assert!(!game.monsters[1].alive);
        assert!(!game.monsters[2].alive);
        assert!(game.victory);
    }

    // ---------------------------------------------------------------------
    // WrithingMass (B5-2)
    // ---------------------------------------------------------------------

    /// WrithingMass.java:139-188 at A0. The 5-move weighted table, the Parasite
    /// latch, and the re-roll guards. The engine's `turn % 3` dealt Flail with
    /// 16 block (Java: damage.get(2).base = 15, and it grants 15 block) and could
    /// never produce the Parasite.
    #[test]
    fn writhingmass_weighted_table_and_parasite_latch() {
        let chains = sampled_move_chains("WrithingMass", 600, 10);
        // Turn-1 census (n=112, live intents): ATTACK 33.0 / ATTACK_DEBUFF 31.2 /
        // ATTACK_DEFEND 30.4 / DEBUFF(Parasite) 5.4. firstMove can only pick the
        // three 1/3 arms, so the engine gives 33/33/33/0 — the 5.4% Parasite rows
        // in the dump are the mod's turn-counter artifact (the same one that puts
        // a 5.4% split-slate into SpikeSlime_L's turn-1 row).
        //
        // CLASSIFICATION CHANGE (documented per the merge protocol): Flail is
        // `Intent.ATTACK_DEFEND` (WrithingMass.java:147), which the battle obs
        // encodes through dim 47 alone (intent damage > 0) — dim 48 is Buff and
        // dim 49 Debuff (game.rs, obs[monster_offset+47..50]), and Flail's 15 Block
        // is not an obs feature. So Flail is indistinguishable from Big Hit / Multi
        // Strike in anything the model sees. `intent_class` mirrors the obs and
        // therefore reports ATTACK_DEFEND as ATTACK, so the reference is merged:
        // ATTACK 33.0 + ATTACK_DEFEND 30.4 = 63.4. The unmerged Multi-vs-Flail
        // split is re-pinned by `move_idx` right below so the merge did not buy
        // a test that cannot fail.
        let t1 = turn_class_dist(&chains, 0);
        assert_share(
            "WrithingMass turn 1 (obs-merged)",
            &t1,
            &[("ATTACK", 33.0 + 30.4), ("ATTACK_DEBUFF", 31.2)],
            8.0,
        );
        let t1_chains: Vec<Vec<Monster>> = chains.iter().map(|c| vec![c[0].clone()]).collect();
        assert!(
            (move_share(&t1_chains, 1) - 33.0).abs() <= 8.0
                && (move_share(&t1_chains, 2) - 30.4).abs() <= 8.0
                && (move_share(&t1_chains, 3) - 31.2).abs() <= 8.0,
            "WrithingMass turn 1 per-move: Multi {:.1}pp / Flail {:.1}pp / Strike {:.1}pp, \
             expected 33.0 / 30.4 / 31.2 +/- 8pp",
            move_share(&t1_chains, 1),
            move_share(&t1_chains, 2),
            move_share(&t1_chains, 3)
        );
        // All-turn census (n=578, live intents): ATTACK 36.5 / ATTACK_DEFEND 27.3 /
        // ATTACK_DEBUFF 26.0 / DEBUFF 10.2. Merged for the same reason: ATTACK
        // 36.5 + ATTACK_DEFEND 27.3 = 63.8.
        let dist = chain_class_dist(&chains);
        assert_share(
            "WrithingMass t1..t10 (obs-merged)",
            &dist,
            &[("ATTACK", 36.5 + 27.3), ("ATTACK_DEBUFF", 26.0), ("DEBUFF", 10.2)],
            8.0,
        );
        // ...and the unmerged per-move sub-shares, so a table that swapped Flail
        // for Multi (or dropped the Flail block constant) still fails here. The
        // census's ATTACK row (36.5) covers BOTH plain-attack moves — Big Hit 32
        // (byte 0) and Multi Strike 7x3 (byte 1) — so those two are pinned
        // jointly; every other census row maps 1:1 onto one move byte.
        let (big_hit, multi, flail, strike, parasite) = (
            move_share(&chains, 0),
            move_share(&chains, 1),
            move_share(&chains, 2),
            move_share(&chains, 3),
            move_share(&chains, 4),
        );
        for (got, want, what) in [
            (big_hit + multi, 36.5, "Big Hit + Multi Strike (census ATTACK)"),
            (flail, 27.3, "Flail 15 + 15 Block (census ATTACK_DEFEND)"),
            (strike, 26.0, "Strike 10 + Weak/Vuln 2 (census ATTACK_DEBUFF)"),
            (parasite, 10.2, "Parasite (census DEBUFF, once per fight)"),
        ] {
            assert!(
                (got - want).abs() <= 8.0,
                "WrithingMass t1..t10: {what} = {got:.1}pp, expected {want:.1}pp +/- 8pp"
            );
        }
        // Constants (damage.get(0..3) = 32 / 7 / 15 / 10).
        for ch in &chains {
            for m in ch {
                match m.move_idx {
                    0 => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (32, 1, Intent::Attack)),
                    1 => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (7, 3, Intent::Attack)),
                    2 => assert_eq!(
                        (m.intent_damage, m.intent_hits, m.intent_block, m.intent),
                        (15, 1, 15, Intent::AttackDefend),
                        "Flail: damage.get(2).base = 15 and it grants 15 block"
                    ),
                    3 => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (10, 1, Intent::AttackDebuff)),
                    _ => assert_eq!(m.intent, Intent::Debuff, "Parasite is Java Intent.STRONG_DEBUFF"),
                }
            }
        }
        // Structural: the Parasite is once per fight, so no battle may show it
        // twice (WrithingMass.java:159 !usedMegaDebuff && !lastMove(4)).
        for ch in &chains {
            let parasites = ch.iter().filter(|m| m.move_idx == 4).count();
            assert!(parasites <= 1, "Parasite is once per fight, saw {} in one battle", parasites);
        }
        // Structural: every move except Big Hit is guarded by `!lastMove(...)`, so
        // none of Multi / Flail / Strike / Parasite may repeat back to back. Big Hit
        // is the one EXCEPTION in the source: the `num < 20` fallback at
        // WrithingMass.java:161-162 fires `setMove(0, ATTACK)` with no !lastMove(0)
        // guard, so a Big Hit can legitimately follow a Big Hit (and very rarely a
        // third time through the same path).
        for ch in &chains {
            for w in ch.windows(2) {
                let (a, b) = (w[0].move_idx, w[1].move_idx);
                assert_ne!((a, b), (1, 1), "WrithingMass.java:175 !lastMove(MULTI)");
                assert_ne!((a, b), (2, 2), "WrithingMass.java:182 !lastMove(FLAIL)");
                assert_ne!((a, b), (3, 3), "WrithingMass.java:167 !lastMove(STRIKE)");
                assert_ne!((a, b), (4, 4), "WrithingMass.java:159 !lastMove(PARASITE)");
            }
        }
    }

    // ---------------------------------------------------------------------
    // Spiker (B5-3)
    // ---------------------------------------------------------------------

    /// Spiker.java:93-104 at A0. Already a faithful transcription; the audit
    /// confirms it and pins the constants. Note the real chain is NOT "2/3 Spike",
    /// it is: a Cut is ALWAYS followed by a Spike (because `num < 50 &&
    /// !lastMove(CUT)` fails right after a Cut, so the source falls through to the
    /// Spike arm), and a Spike is followed by a Cut 50% of the time. That gives a
    /// ~50/50 stationary split plus a Spike-majority on turn 2 — exactly what the
    /// dumps show (turn 1: ATTACK 54.0 / BUFF 46.0; turn 2: ATTACK 20.4 / BUFF
    /// 79.6, n=334). Once `thornsCount > 5` (STARTING_THORNS 3 + 6 forges x 2 = 15
    /// Thorns) the forging stops and every remaining turn is a Cut.
    #[test]
    fn spiker_cut_forces_a_spike_and_six_forges_is_the_cap() {
        let battles = 600usize;
        let turns = 8usize;
        let mut chains = Vec::with_capacity(battles);
        for b in 0..battles {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(battle_seed(b as u64));
            let mut m = Monster::new("Spiker", 1.0, &mut rng);
            assert_eq!(m.thorns, 3, "STARTING_THORNS = 3 (Spiker.java:37, L73)");
            let mut chain = Vec::with_capacity(turns);
            // Turn 1 is the construction roll itself (see `sampled_move_chains`).
            // The takeTurn hook is applied to it too, because `thornsCount` is
            // advanced when the Spike EXECUTES (Spiker.java:86) and the next roll
            // reads it; game.rs:2378-2382 is the engine's copy of that hook.
            if m.intent == Intent::Buff {
                m.charge_count += 1;
                m.thorns += 2;
            }
            chain.push(m.clone());
            // Turns 2..=turns: one `turn += 1` + one roll each, mirroring the end
            // of every player turn in game.rs.
            for t in 1..turns {
                m.turn = t as i32;
                m.roll_intent(60, &mut rng);
                if m.intent == Intent::Buff {
                    m.charge_count += 1;
                    m.thorns += 2;
                }
                chain.push(m.clone());
            }
            chains.push(chain);
        }

        // Turn 1 (n=511): ATTACK 54.0 / BUFF 46.0.
        let t1 = turn_class_dist(&chains, 0);
        assert_share("Spiker turn 1", &t1, &[("ATTACK", 54.0), ("BUFF", 46.0)], 8.0);
        // Turn 2 (n=334): ATTACK 20.4 / BUFF 79.6 — the Cut -> Spike forcing.
        let t2 = turn_class_dist(&chains, 1);
        assert_share("Spiker turn 2", &t2, &[("ATTACK", 20.4), ("BUFF", 79.6)], 8.0);

        // Constants: ATTACK_DMG 7, BUFF_AMT 2.
        for ch in &chains {
            for m in ch {
                match m.move_idx {
                    1 => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (7, 1, Intent::Attack)),
                    _ => assert_eq!((m.intent_damage, m.intent_hits), (0, 0), "Spike has no damage"),
                }
            }
        }
        // Structural.
        for ch in &chains {
            let mut forges_before = 0usize;
            for w in ch.windows(2) {
                assert!(
                    !(w[0].move_idx == 1 && w[1].move_idx == 1) || forges_before >= 6,
                    "Spiker.java:99 !lastMove(ATTACK) forces a Spike right after a Cut \
                     until thornsCount > 5"
                );
                if w[0].intent == Intent::Buff {
                    forges_before += 1;
                }
            }
            // thornsCount > 5 forbids a 7th forge, and once the 6th has landed every
            // later turn is a Cut (Spiker.java:95-98).
            let forges = ch.iter().filter(|m| m.intent == Intent::Buff).count();
            assert!(forges <= 6, "thornsCount > 5 forbids a 7th forge, saw {}", forges);
            if forges == 6 {
                let sixth = ch.iter().rposition(|m| m.intent == Intent::Buff).unwrap();
                for m in &ch[sixth + 1..] {
                    assert_eq!(m.move_idx, 1, "after 6 forges every turn is a Cut");
                }
            }
        }
        // Thorns bookkeeping: 3 starting + 2 per executed forge.
        for ch in &chains {
            let mut expected_thorns = 3i32;
            for m in ch {
                if m.intent == Intent::Buff {
                    expected_thorns += 2;
                }
                assert_eq!(m.thorns, expected_thorns, "Spike grants exactly 2 Thorns");
            }
        }
    }

    // ---------------------------------------------------------------------
    // SlaverBlue (B6-4)
    // ---------------------------------------------------------------------

    /// SlaverBlue.java:105-124 at A0. There is NO Trip move: the list is Stab 12
    /// (ATTACK) and Rake 7 + Weak 1 (ATTACK_DEBUFF) with `!lastTwoMoves` guards on
    /// both, and the opening is `num >= 40` -> Stab.
    #[test]
    fn slaverblue_stab_and_rake_no_trip() {
        // The DEBUFF class must be unreachable: the Blue Slaver never telegraphs a
        // pure debuff (the old engine telegraphed Trip on turn 0 and game.rs:2440
        // turned that into a phantom +1 Weak on the player).
        let chains = sampled_move_chains("SlaverBlue", 600, 10);
        for ch in &chains {
            for m in ch {
                assert_ne!(m.intent, Intent::Debuff, "SlaverBlue has no Trip/debuff move");
                assert!(
                    matches!(m.intent, Intent::Attack | Intent::AttackDebuff),
                    "only Stab (ATTACK) and Rake (ATTACK_DEBUFF) exist, saw {:?}",
                    m.intent
                );
            }
        }
        // Turn-1 census (n=1800): ATTACK 63.3 / ATTACK_DEBUFF 36.7.
        let t1 = turn_class_dist(&chains, 0);
        assert_share("SlaverBlue turn 1", &t1, &[("ATTACK", 63.3), ("ATTACK_DEBUFF", 36.7)], 8.0);
        // All-turn census (n=6005): ATTACK 58.2 / ATTACK_DEBUFF 41.8.
        let dist = chain_class_dist(&chains);
        assert_share(
            "SlaverBlue t1..t10",
            &dist,
            &[("ATTACK", 58.2), ("ATTACK_DEBUFF", 41.8)],
            8.0,
        );
        // Constants: STAB_DMG 12 / RAKE_DMG 7 + weakAmt 1.
        for ch in &chains {
            for m in ch {
                match m.move_idx {
                    1 => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (12, 1, Intent::Attack)),
                    _ => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (7, 1, Intent::AttackDebuff)),
                }
            }
            // Structural: Rake -> Rake was impossible before (the old `turn % 2`
            // alternation allowed it) and Java forbids BOTH moves' third repeat.
            for w in ch.windows(3) {
                assert!(
                    !(w[0].move_idx == 4 && w[1].move_idx == 4 && w[2].move_idx == 4),
                    "SlaverBlue.java:119-122 lastTwoMoves(RAKE) forbids three Rakes"
                );
                assert!(
                    !(w[0].move_idx == 1 && w[1].move_idx == 1 && w[2].move_idx == 1),
                    "SlaverBlue.java:107-109 lastTwoMoves(STAB) forbids three Stabs"
                );
            }
        }
    }

    // ---------------------------------------------------------------------
    // Spiker / SpikeSlime_S / SpikeSlime_M / SpikeSlime_L (B6-8, B6-9)
    // ---------------------------------------------------------------------

    /// SpikeSlime_S.java:68-71: getMove is an unconditional `setMove(TACKLE,
    /// ATTACK, 5)`. The engine invented a Frail Lick on odd turns. Real turn-1
    /// census (n=1760): ATTACK 99.9% with no DEBUFF row anywhere.
    #[test]
    fn spikeslime_s_is_a_single_tackle() {
        for seed in 0..300u64 {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(battle_seed(seed));
            let m = Monster::new("SpikeSlime_S", 1.0, &mut rng);
            assert_eq!(m.intent, Intent::Attack);
            assert_eq!(m.intent_damage, 5, "TACKLE_DAMAGE = 5 at A0");
            assert_eq!(m.intent_hits, 1);
            assert_eq!(m.intent_slimed, 0);
        }
        let chains = sampled_move_chains("SpikeSlime_S", 400, 12);
        for ch in &chains {
            for m in ch {
                assert_eq!(m.move_idx, 1, "the small Spike Slime has exactly one move");
                assert_eq!(m.intent, Intent::Attack);
            }
        }
    }

    /// SpikeSlime_M.java:137-146 / SpikeSlime_L.java:87-112 at A0: 30% Flame
    /// Tackle / 70% Frail Lick (the engine was a flat 50/50). Live-intent turn-1
    /// census: M DEBUFF 70.8 / ATTACK_DEBUFF 28.8 (n=1474), L DEBUFF 67.0 /
    /// ATTACK_DEBUFF 27.6 (n=442).
    #[test]
    fn spikeslime_ml_thirty_seventy_split() {
        for (name, tackle, slimed, want_debuff, want_ad) in [
            ("SpikeSlime_M", 8, 1, 70.8, 28.8),
            ("SpikeSlime_L", 16, 2, 67.0, 27.6),
        ] {
            let chains = sampled_move_chains(name, 600, 12);
            let t1 = turn_class_dist(&chains, 0);
            assert_share(
                &format!("{name} turn 1"),
                &t1,
                &[("DEBUFF", want_debuff), ("ATTACK_DEBUFF", want_ad)],
                8.0,
            );
            for ch in &chains {
                for m in ch {
                    match m.move_idx {
                        1 => assert_eq!(
                            (m.intent_damage, m.intent_slimed, m.intent),
                            (tackle, slimed, Intent::AttackDebuff),
                            "{name} Flame Tackle"
                        ),
                        _ => assert_eq!((m.intent_damage, m.intent_slimed), (0, 0), "{name} Lick"),
                    }
                }
                // Structural: !lastTwoMoves(1) / !lastTwoMoves(4).
                for w in ch.windows(3) {
                    assert!(
                        !(w[0].move_idx == 1 && w[1].move_idx == 1 && w[2].move_idx == 1),
                        "{name}: three Flame Tackles in a row are impossible"
                    );
                    assert!(
                        !(w[0].move_idx == 4 && w[1].move_idx == 4 && w[2].move_idx == 4),
                        "{name}: three Licks in a row are impossible"
                    );
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // FungiBeast (B6-10)
    // ---------------------------------------------------------------------

    /// FungiBeast.java:94-107 at A0: 60% Bite 6 / 40% Grow (+3 Str), with
    /// `!lastTwoMoves(BITE)` and `!lastMove(GROW)` guards. The engine had both
    //  branches inverted AND deterministic. Live-intent turn-1 census (n=2409):
    /// ATTACK 62.7 / BUFF 37.3.
    #[test]
    fn fungibeast_bite_sixty_grow_forty() {
        let chains = sampled_move_chains("FungiBeast", 600, 10);
        let t1 = turn_class_dist(&chains, 0);
        assert_share("FungiBeast turn 1", &t1, &[("ATTACK", 62.7), ("BUFF", 37.3)], 8.0);
        let dist = chain_class_dist(&chains);
        assert_share(
            "FungiBeast t1..t10",
            &dist,
            &[("ATTACK", 65.0), ("BUFF", 35.0)],
            8.0,
        );
        for ch in &chains {
            for m in ch {
                match m.move_idx {
                    1 => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (6, 1, Intent::Attack)),
                    _ => assert_eq!((m.intent_damage, m.intent_hits), (0, 0), "Grow has no damage"),
                }
            }
            // Structural: a Grow may never follow a Grow (FungiBeast.java:102-105).
            for w in ch.windows(2) {
                assert!(
                    !(w[0].move_idx == 2 && w[1].move_idx == 2),
                    "FungiBeast.java:102 lastMove(GROW) -> Bite: two Grows in a row are impossible"
                );
            }
            for w in ch.windows(3) {
                assert!(
                    !(w[0].move_idx == 1 && w[1].move_idx == 1 && w[2].move_idx == 1),
                    "FungiBeast.java:97 lastTwoMoves(BITE) forbids three Bites"
                );
            }
        }
    }

    // ---------------------------------------------------------------------
    // Nemesis (B5-11)
    // ---------------------------------------------------------------------

    /// Nemesis.java:137-185 at A0. The Scythe is gated by `scytheCooldown`
    /// (decremented on EVERY getMove, reset to SCYTHE_COOLDOWN_TURNS = 2 on use),
    /// not by `turn % 3`, and the Fire hit is `fireDmg = 6` at A0 (the engine used
    /// 7, the A>=3 value), so a Fire turn is 18 damage, not 21.
    ///
    /// Census comparison notes (Nemesis is the thinnest row in the doc, n=71):
    ///  * the doc's "ATTACK 53% / DEBUFF 25% / PASSIVE 21%" becomes ATTACK 64.8 /
    ///    DEBUFF 35.2 once the flag-stripped records are merged back into their
    ///    live intent. With n=71 that row is ~2.4 sigma away from the source's
    ///    50/50 opening coin flip, so the source-mandated 50/50 is the target.
    ///  * the all-turn row (n=333, ATTACK 77.5 / DEBUFF 22.5) is battle-length
    ///    weighted and is NOT used: the source's stationary split is ATTACK ~68 /
    ///    DEBUFF ~32, and real per-turn rows rise above it on turns 2-3 because a
    ///    Scythe (always ATTACK) is still inside its cooldown. The per-turn
    ///    comparison below is the apples-to-apples one.
    #[test]
    fn nemesis_cooldown_gated_randomizer_and_a0_fire_dmg() {
        let chains = sampled_move_chains("Nemesis", 600, 12);
        // Turn 1: Nemesis.java:142-147 — a 50/50 coin flip (`num` only).
        let t1 = turn_class_dist(&chains, 0);
        assert_share("Nemesis turn 1", &t1, &[("ATTACK", 50.0), ("DEBUFF", 50.0)], 8.0);
        // Turns 2-3 (real per-turn: ATTACK 80.3 and 69.7 -> mean 75.0).
        let mut t23: std::collections::HashMap<&'static str, usize> = std::collections::HashMap::new();
        for m in chains.iter().flat_map(|c| c[1..3].iter()) {
            *t23.entry(intent_class(m)).or_insert(0) += 1;
        }
        let mut t23: Vec<_> = t23.into_iter().collect();
        t23.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        assert_share("Nemesis turns 2-3", &t23, &[("ATTACK", 75.0), ("DEBUFF", 25.0)], 8.0);

        let mut saw_scythe = 0usize;
        let mut saw_fire = 0usize;
        let mut saw_burn = 0usize;
        for ch in &chains {
            let mut last_scythe: Option<usize> = None;
            for (i, m) in ch.iter().enumerate() {
                match m.move_idx {
                    3 => {
                        saw_scythe += 1;
                        assert_eq!((m.intent_damage, m.intent_hits, m.intent), (45, 1, Intent::Attack), "SCYTHE_DMG 45");
                        // SCYTHE_COOLDOWN_TURNS = 2: the next two turns cannot be a
                        // Scythe, and the -1-on-entry decrement makes the soonest
                        // return exactly two turns later.
                        if let Some(j) = last_scythe {
                            assert!(i - j >= 2, "Scythe cooldown = 2 turns, saw turns {} and {}", j, i);
                        }
                        last_scythe = Some(i);
                    }
                    4 => {
                        saw_burn += 1;
                        assert_eq!((m.intent_damage, m.intent_hits), (0, 0), "Burn is a 3-Burn-card debuff");
                    }
                    _ => {
                        saw_fire += 1;
                        assert_eq!(
                            (m.intent_damage, m.intent_hits, m.intent),
                            (6, 3, Intent::Attack),
                            "fireDmg = 6 at A0 (Nemesis.java:75), 3 hits -> 18/turn"
                        );
                    }
                }
            }
            // Structural: !lastMove(SCYTHE) means no back-to-back Scythes at all.
            for w in ch.windows(2) {
                assert!(!(w[0].move_idx == 3 && w[1].move_idx == 3), "Nemesis.java:150 !lastMove(SCYTHE)");
            }
        }
        assert!(saw_scythe > 0 && saw_fire > 0 && saw_burn > 0, "all three Nemesis moves must be reachable");
    }

    // ---------------------------------------------------------------------
    // AcidSlime_S / _M / _L (B6-12)
    // ---------------------------------------------------------------------

    /// AcidSlime_S.java:77-90 + takeTurn():60-75. The opening roll is
    /// `aiRng.randomBoolean()`, but takeTurn then FORCES the next move, so after
    /// the coin flip the fight strictly alternates. Live-intent turn-1 census
    /// (n=1478): ATTACK 47.6 / DEBUFF 52.4, and turn k is the exact complement of
    /// turn k-1 in the dumps (58.4 / 41.9 / 60.4 / 40.7 / 61.7 ...).
    #[test]
    fn acidslime_s_opening_flip_then_strict_alternation() {
        let chains = sampled_move_chains("AcidSlime_S", 600, 12);
        let t1 = turn_class_dist(&chains, 0);
        assert_share("AcidSlime_S turn 1", &t1, &[("ATTACK", 47.6), ("DEBUFF", 52.4)], 8.0);
        let dist = chain_class_dist(&chains);
        assert_share("AcidSlime_S t1..t12", &dist, &[("ATTACK", 50.6), ("DEBUFF", 49.4)], 8.0);
        for ch in &chains {
            for m in ch {
                match m.move_idx {
                    1 => assert_eq!((m.intent_damage, m.intent_hits, m.intent), (3, 1, Intent::Attack)),
                    _ => assert_eq!((m.intent_damage, m.intent_hits), (0, 0), "Lick has no damage"),
                }
            }
            // Structural: the strict alternation Java's takeTurn setMove enforces.
            for w in ch.windows(2) {
                assert_ne!(w[0].move_idx, w[1].move_idx, "AcidSlime_S strictly alternates Tackle/Lick");
            }
        }
    }

    /// AcidSlime_M.java:102-163 / AcidSlime_L.java:148-208 at A0: 30% Wound
    /// Tackle / 40% Tackle / 30% Lick (the engine was a flat 1/3-1/3-1/3).
    /// Live-intent turn-1 census: M ATTACK 40.7 / DEBUFF 29.9 / ATTACK_DEBUFF
    /// 29.4 (n=1450); L ATTACK 38.2 / DEBUFF 29.5 / ATTACK_DEBUFF 28.3 (n=474).
    #[test]
    fn acidslime_ml_table_and_constants() {
        for (name, wound, slimed, tackle, want) in [
            ("AcidSlime_M", 7, 1, 10, [40.7, 29.9, 29.4]),
            ("AcidSlime_L", 11, 2, 16, [38.2, 29.5, 28.3]),
        ] {
            let chains = sampled_move_chains(name, 600, 10);
            let t1 = turn_class_dist(&chains, 0);
            assert_share(
                &format!("{name} turn 1"),
                &t1,
                &[("ATTACK", want[0]), ("DEBUFF", want[1]), ("ATTACK_DEBUFF", want[2])],
                8.0,
            );
            let dist = chain_class_dist(&chains);
            // All-turn census (n=M 10146 / L 4093 live): M DEBUFF 35.5 / ATTACK 32.9 /
            // ATTACK_DEBUFF 31.6; L DEBUFF 28.9 / ATTACK 28.0 / ATTACK_DEBUFF 26.1
            // plus a split-slate the engine models in take_damage instead.
            let (d, a, ad) = if name == "AcidSlime_M" {
                (35.5, 32.9, 31.6)
            } else {
                (34.8, 33.7, 31.4) // renormalised: L's raw rows carry a ~17% split-slate
            };
            assert_share(&format!("{name} t1..t10"), &dist, &[("DEBUFF", d), ("ATTACK", a), ("ATTACK_DEBUFF", ad)], 8.0);
            for ch in &chains {
                for m in ch {
                    match m.move_idx {
                        1 => assert_eq!(
                            (m.intent_damage, m.intent_slimed, m.intent),
                            (wound, slimed, Intent::AttackDebuff),
                            "{name} Wound Tackle"
                        ),
                        2 => assert_eq!((m.intent_damage, m.intent_slimed, m.intent), (tackle, 0, Intent::Attack), "{name} Tackle"),
                        _ => assert_eq!((m.intent_damage, m.intent_slimed), (0, 0), "{name} Lick"),
                    }
                }
                for w in ch.windows(3) {
                    assert!(
                        !(w[0].move_idx == 1 && w[1].move_idx == 1 && w[2].move_idx == 1),
                        "{name}: three Wound Tackles in a row are impossible"
                    );
                    assert!(
                        !(w[0].move_idx == 4 && w[1].move_idx == 4 && w[2].move_idx == 4),
                        "{name}: three Licks in a row are impossible"
                    );
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // LouseNormal / LouseDefensive (B6-13)
    // ---------------------------------------------------------------------

    /// LouseNormal.java:124-148 / LouseDefensive.java:127-151 at A0: 75% Bite /
    /// 25% the second move (Grow +3 Str for the red louse, Spit Web Weak 2 for
    /// the green one), with `!lastTwoMoves` guards on both. The engine's
    /// `turn % 4` pinned the non-Bite move to every 4th turn and made the
    /// triple-Bite run the real game forbids unreachable... and, conversely,
    /// legal.
    /// Live-intent turn-1 census: Normal ATTACK 74.5 / BUFF 25.5 (n=3218),
    /// Defensive ATTACK 77.2 / DEBUFF 22.8 (n=3287).
    #[test]
    fn louses_bite_seventy_five_and_the_other_move() {
        for (name, other, atk_want, other_want) in [
            ("LouseNormal", "BUFF", 74.5, 25.5),
            ("LouseDefensive", "DEBUFF", 77.2, 22.8),
        ] {
            let chains = sampled_move_chains(name, 600, 12);
            let t1 = turn_class_dist(&chains, 0);
            assert_share(&format!("{name} turn 1"), &t1, &[("ATTACK", atk_want), (other, other_want)], 8.0);
            for ch in &chains {
                for m in ch {
                    match m.move_idx {
                        3 => {
                            assert_eq!(m.intent, Intent::Attack, "{name}: Bite");
                            assert!((5..=7).contains(&m.intent_damage), "A0 biteDamage is monsterHpRng.random(5,7)");
                        }
                        _ => {
                            assert_eq!(m.intent_damage, 0, "{name}: the other move deals no damage");
                            if name == "LouseNormal" {
                                assert_eq!(m.intent, Intent::Buff, "LouseNormal.java:130 Grow (+3 Str)");
                            } else {
                                assert_eq!(m.intent, Intent::Debuff, "LouseDefensive.java:143 Spit Web (Weak 2)");
                            }
                        }
                    }
                }
                // Structural: neither move may appear three times in a row.
                for w in ch.windows(3) {
                    assert!(
                        !(w[0].move_idx == 3 && w[1].move_idx == 3 && w[2].move_idx == 3),
                        "{name}.java lastTwoMoves(BITE) forbids three Bites"
                    );
                    assert!(
                        !(w[0].move_idx == 4 && w[1].move_idx == 4 && w[2].move_idx == 4),
                        "{name}.java lastTwoMoves(4) forbids three of the other move"
                    );
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // Looter / Mugger (B6-6, B6-7)
    // ---------------------------------------------------------------------

    /// Looter.java:186-189 (A0) and Mugger.java:178-180 (A0). `getMove` is a
    /// CONSTANT Mug in both (both files: `setMove((byte)1, Intent.ATTACK,
    /// damage.get(0).base)`, and damage.get(0) is `swipeDmg`) — the cadence lives
    /// in takeTurn: Mug, Mug, then 50% Smoke Bomb (0 damage + escapeDef Block) /
    /// 50% the big swipe, then Smoke Bomb (and then ESCAPE, which game.rs cannot
    /// model). Ascension-0 constants, read from the constructors:
    ///   Looter.java:69-70  swipeDmg 10, lungeDmg 12   (A2 = 11 / 14)
    ///   Looter.java:42     escapeDef 6
    ///   Mugger.java:67-68  swipeDmg 10, bigSwipeDmg 16 (A2 = 11 / 18)
    ///   Mugger.java:43     escapeDef 11
    /// so the engine's 10 / 12 / 6 and 10 / 16 / 11 are the A0 values, not a
    /// leftover A2 set.
    ///
    /// HARNESS FIX: this test used its own inline loop with the same off-by-one
    /// `sampled_move_chains` had (it discarded `Monster::new`'s roll), so `ch[0]`
    /// was the SECOND Mug and `ch[1]` — labelled "turn 2" — was really turn 3, the
    /// 50/50 Lunge branch. That is exactly what the `left: 12, right: 10` failure
    /// was: 12 is the A0 `lungeDmg` (Looter.java:70) landing where the second Mug
    /// (swipeDmg 10, Looter.java:69) was expected. The constants were already
    /// right; the turn index was not.
    ///
    /// Real dumps confirm the cadence exactly: t1 Mug 10, t2 Mug 10, t3 50/50
    /// Smoke Bomb (DEFEND, 0 dmg) / Lunge 12, t4 Smoke Bomb (if Lunge) else ESCAPE,
    /// t5 ESCAPE.
    #[test]
    fn looters_mug_twice_then_smoke_bomb_or_lunge() {
        for (name, mug, lunge, block) in [
            ("Looter", 10, 12, 6),
            ("Mugger", 10, 16, 11),
        ] {
            const BATTLES: usize = 600;
            const TURNS: usize = 5;
            let mut chains = Vec::with_capacity(BATTLES);
            for b in 0..BATTLES {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(battle_seed(b as u64));
                let mut m = Monster::new(name, 1.0, &mut rng);
                let mut chain = Vec::with_capacity(TURNS);
                // Turn 1 is the construction roll (see `sampled_move_chains`); the
                // loop below then mirrors game.rs's one-roll-per-player-turn.
                chain.push(m.clone());
                for t in 1..TURNS {
                    m.turn = t as i32;
                    m.roll_intent(60, &mut rng);
                    chain.push(m.clone());
                }
                chains.push(chain);
            }

            // Turn 1 is ALWAYS the Mug (census: Looter ATTACK 98%, Mugger ATTACK 95%).
            for ch in &chains {
                assert_eq!(ch[0].intent, Intent::Attack, "{name}.java getMove is a constant Mug");
                assert_eq!(ch[0].intent_damage, mug, "{name} Mug (A0 swipeDmg)");
                assert_eq!(ch[0].intent_hits, 1);
                // ...and so is turn 2 (takeTurn only branches on the 2nd slash).
                assert_eq!(ch[1].intent, Intent::Attack, "{name} takes a second Mug");
                assert_eq!(ch[1].intent_damage, mug);
            }
            // Turn 3: the 50/50 Smoke Bomb / Lunge.
            let t3 = turn_class_dist(&chains, 2);
            assert_share(&format!("{name} turn 3"), &t3, &[("ATTACK", 50.0), ("PASSIVE", 50.0)], 8.0);
            let mut smoke = 0usize;
            let mut lunge_turns = 0usize;
            for ch in &chains {
                let m = &ch[2];
                match m.move_idx {
                    2 => {
                        // Smoke Bomb: Intent.DEFEND, 0 damage, escapeDef block.
                        assert_eq!(m.intent, Intent::Defend, "{name}: Java setMove(SMOKE_BOMB, Intent.DEFEND)");
                        assert_eq!(m.intent_damage, 0, "Smoke Bomb deals NO damage");
                        assert_eq!(m.intent_hits, 0);
                        assert_eq!(m.intent_block, block, "{name} escapeDef");
                        smoke += 1;
                        // Turn 4 after a Smoke Bomb is the (unmodellable) escape.
                        assert_eq!(ch[3].intent, Intent::Unknown, "{name} escapes after the Smoke Bomb");
                        assert_eq!(ch[3].intent_damage, 0);
                        assert_eq!(ch[4].intent, Intent::Unknown, "escape latches until game.rs models it");
                    }
                    _ => {
                        lunge_turns += 1;
                        assert_eq!(m.intent, Intent::Attack);
                        assert_eq!(m.intent_damage, lunge, "{name} Lunge (A0 bigSwipeDmg)");
                        // Turn 4 after a Lunge is always the Smoke Bomb.
                        let m4 = &ch[3];
                        assert_eq!(m4.intent, Intent::Defend);
                        assert_eq!(m4.intent_damage, 0);
                        assert_eq!(m4.intent_block, block);
                        assert_eq!(ch[4].intent, Intent::Unknown);
                    }
                }
            }
            let n = chains.len();
            assert!((smoke as f64 - n as f64 / 2.0).abs() <= 0.08 * n as f64, "{name}: Smoke Bomb must be ~50%, saw {smoke}/{n}");
            assert!(lunge_turns > 0 && smoke > 0, "{name}: both branches must be reachable");
        }
    }

    // NOTE (Donu, Sentry) — the two rows where `expected` deliberately differs from
    // the census doc, because the doc's row does not reproduce from the dumps it
    // cites (_sts_instances/p*/obsdump*.jsonl) and contradicts the decompiled
    // source. Both are recorded here rather than silently "corrected", because
    // fixing them needs a `roll_intent` move-table change, which is out of scope
    // for the fidelity25 seed fix:
    //
    //  * Donu: docs/REAL_TURN1_CENSUS.md says ATTACK_DEBUFF 100% (n=135), but
    //    re-deriving the same census (snap.turn == 1, intent flags 47/48/49) gives
    //    BUFF 135/135 — and Donu.java's constructor is `this.isAttacking = false;`
    //    so `getMove` necessarily picks Circle of Protection (Intent.BUFF) first.
    //    The doc's row is Deca's distribution duplicated onto Donu. Deca's own
    //    constructor is `this.isAttacking = true;` and its ATTACK_DEBUFF 135/135
    //    row does reproduce. The engine already produces BUFF, i.e. the correct
    //    value, so the test pins BUFF.
    //
    //  * Sentry: the doc says DEBUFF 99% (n=4951, ATTACK 0.3%), but the same
    //    re-derivation gives DEBUFF 69% / ATTACK 31% (n=4951). Sentry.java decides
    //    the opening with `AbstractDungeon.getMonsters().monsters.lastIndexOf(this) % 2`
    //    => slot 0 and 2 Bolt (DEBUFF), slot 1 Beam (ATTACK): exactly the observed
    //    2:1 split. So no Sentry is single-valued in the real game, and the engine
    //    pins its own current value (ATTACK for the `Sentry_Left`/`Sentry_Right`/
    //    `Sentries` arm, DEBUFF for `Sentry_Mid`) — which is the inverse of
    //    Sentry.java's parity. Left as-is by the fidelity25 scope rule.

    #[test]
    fn test_bronze_orb_turn1_stasis_rate_and_record_move() {
        let deck = vec![Card::new(CardId::Strike_R, false); 6];
        let mut stasis_count = 0usize;
        let n_seeds = 400u64;
        for seed in 1..=n_seeds {
            let mut g = Game::new(deck.clone(), vec!["BronzeAutomaton".to_string()], 1.0, seed, vec![]);
            g.run_monster_turn();
            assert_eq!(g.monsters.len(), 3);
            if g.monsters[0].intent == Intent::Debuff {
                stasis_count += 1;
            }
        }
        let rate = stasis_count as f64 / n_seeds as f64;
        assert!(
            (0.65..=0.85).contains(&rate),
            "BronzeOrb Turn-1 Stasis rate must be ~0.75 (in [0.65, 0.85]), got {rate:.3} ({stasis_count}/{n_seeds})"
        );

        // Verify record_move prevents 3 consecutive Beams or 3 consecutive Supports
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut orb = Monster::new_unrolled("BronzeOrb", 1.0, &mut rng);
        orb.used_stasis = true;
        let mut consec_beam = 0usize;
        let mut consec_support = 0usize;
        for _ in 0..200 {
            orb.roll_intent(80, &mut rng);
            assert_ne!(orb.last_move, 255, "BronzeOrb must update last_move via record_move");
            if orb.move_idx == AUTO_ORB_BEAM {
                consec_beam += 1;
                consec_support = 0;
            } else if orb.move_idx == AUTO_ORB_SUPPORT {
                consec_support += 1;
                consec_beam = 0;
            }
            assert!(consec_beam <= 2, "BronzeOrb must never roll >2 Beams in a row");
            assert!(consec_support <= 2, "BronzeOrb must never roll >2 Supports in a row");
        }
    }

    #[test]
    fn test_act2_bosses_a0_a2_a4_a9_a19_exact_scaling() {
        let make_game_asc = |deck: Vec<Card>, monsters: Vec<String>, seed: u64, asc: u8| -> Game {
            Game::new_with_run_state_and_ascension(
                deck, monsters, 1.0, seed, vec![], 80, 80, [None; 5], 0, 0, 0, 0, 0, 0, 0, 15, asc,
            )
        };
        // 1) BronzeAutomaton & BronzeOrb
        for (asc, exp_auto_hp, orb_min, orb_max, exp_flail, exp_beam, exp_b_block, exp_b_str) in [
            (0u8, 300, 52, 58, 7, 45, 9, 3),
            (2u8, 300, 52, 58, 7, 45, 9, 3),
            (4u8, 300, 52, 58, 8, 50, 9, 4),
            (9u8, 320, 54, 60, 8, 50, 12, 4),
            (19u8, 320, 54, 60, 8, 50, 12, 4),
        ] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
            let mut auto = Monster::new_with_ascension("BronzeAutomaton", 1.0, asc, &mut rng);
            assert_eq!(auto.max_hp, exp_auto_hp, "Automaton A{asc} HP");
            auto.turn = 1;
            auto.roll_intent(80, &mut rng);
            assert_eq!(auto.intent_damage, exp_flail, "Automaton A{asc} Flail");
            auto.turn = 2;
            auto.roll_intent(80, &mut rng);
            assert_eq!(auto.intent_block, exp_b_block, "Automaton A{asc} Boost block");
            auto.num_turns = AUTO_BEAM_TURN;
            auto.turn = 5;
            auto.roll_intent(80, &mut rng);
            assert_eq!(auto.intent_damage, exp_beam, "Automaton A{asc} Hyperbeam");
            if asc >= 19 {
                auto.turn = 6;
                auto.roll_intent(80, &mut rng);
                assert_eq!(auto.move_idx, AUTO_BOOST, "Automaton A19+ uses Boost right after Hyperbeam (no Stun)");
            }

            let deck = vec![Card::new(CardId::Strike_R, false); 6];
            let mut g_auto = make_game_asc(deck, vec!["BronzeAutomaton".to_string()], 100 + asc as u64, asc);
            g_auto.run_monster_turn();
            assert!(
                (orb_min..=orb_max).contains(&g_auto.monsters[0].max_hp),
                "BronzeOrb A{asc} HP {} not in {}..={}",
                g_auto.monsters[0].max_hp, orb_min, orb_max
            );
            g_auto.monsters[0].used_stasis = true;
            g_auto.monsters[0].roll_intent(80, &mut rng);
            if g_auto.monsters[0].intent == Intent::Attack {
                assert_eq!(g_auto.monsters[0].intent_damage, 8, "BronzeOrb A{asc} Beam stays 8");
            }
            // Verify Boost execution grants exact Str
            g_auto.monsters[1].intent = Intent::Buff;
            g_auto.monsters[1].move_idx = AUTO_BOOST;
            g_auto.monsters[1].strength = 0;
            g_auto.run_monster_turn();
            assert_eq!(g_auto.monsters[1].strength, exp_b_str, "Automaton A{asc} Boost Str");
        }

        // 2) TheCollector & TorchHead (HP rolled 38..40 / 40..45, dmg always 7, Mega Buff Block A19 = 23)
        for (asc, exp_col_hp, th_min, th_max, exp_fb, exp_th_dmg, exp_blk, exp_str) in [
            (0u8, 282, 38, 40, 18, 7, 15, 3),
            (2u8, 282, 38, 40, 18, 7, 15, 3),
            (4u8, 282, 38, 40, 21, 7, 15, 4),
            (9u8, 300, 40, 45, 21, 7, 18, 4),
            (19u8, 300, 40, 45, 21, 7, 23, 5),
        ] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(22);
            let mut th = Monster::new_with_ascension("TorchHead", 1.0, asc, &mut rng);
            th.roll_intent(80, &mut rng);
            assert_eq!(th.intent_damage, exp_th_dmg, "TorchHead A{asc} dmg");

            let deck = vec![Card::new(CardId::Strike_R, false); 6];
            let mut g_col = make_game_asc(deck, vec!["TheCollector".to_string()], 200 + asc as u64, asc);
            assert_eq!(g_col.monsters[0].max_hp, exp_col_hp, "Collector A{asc} HP");
            g_col.run_monster_turn(); // spawns 2 TorchHeads
            assert!(
                (th_min..=th_max).contains(&g_col.monsters[0].max_hp),
                "Spawned TorchHead A{asc} HP {} not in {}..={}",
                g_col.monsters[0].max_hp, th_min, th_max
            );
            assert_eq!(g_col.monsters[0].intent_damage, exp_th_dmg, "Spawned TorchHead A{asc} dmg");

            // Test Revive TorchHead A{asc} HP & dmg
            g_col.monsters[0].alive = false;
            g_col.monsters[0].current_hp = 0;
            g_col.monsters[2].move_idx = 5;
            g_col.monsters[2].intent = Intent::Unknown;
            g_col.run_monster_turn();
            assert!(g_col.monsters[0].alive);
            assert!(
                (th_min..=th_max).contains(&g_col.monsters[0].max_hp),
                "Revived TorchHead A{asc} HP {} not in {}..={}",
                g_col.monsters[0].max_hp, th_min, th_max
            );
            assert_eq!(g_col.monsters[0].intent_damage, exp_th_dmg, "Revived TorchHead A{asc} dmg");

            // Test Fireball and Mega Buff Str/Block
            let col = &mut g_col.monsters[2];
            col.turn = 2;
            let mut saw_fb = false;
            let mut saw_buff = false;
            for _ in 0..20 {
                col.roll_intent(80, &mut rng);
                if col.intent == Intent::Attack {
                    assert_eq!(col.intent_damage, exp_fb, "Collector A{asc} Fireball");
                    saw_fb = true;
                } else if col.intent == Intent::Buff {
                    assert_eq!(col.intent_block, exp_blk, "Collector A{asc} Buff block");
                    saw_buff = true;
                }
            }
            assert!(saw_fb && saw_buff);
            g_col.monsters[2].intent = Intent::Buff;
            g_col.monsters[2].move_idx = 3;
            let str_before = g_col.monsters[2].strength;
            g_col.run_monster_turn();
            assert_eq!(g_col.monsters[2].strength - str_before, exp_str, "Collector A{asc} Buff Str");
        }

        // 3) Champ (forgeAmt A0-8=5, A9-18=6, A19=7)
        for (asc, exp_hp, exp_slash, exp_slap, exp_blk, exp_forge, exp_str, exp_anger_str) in [
            (0u8, 420, 16, 12, 15, 5, 2, 6),
            (2u8, 420, 16, 12, 15, 5, 2, 6),
            (4u8, 420, 18, 14, 15, 5, 3, 9),
            (9u8, 440, 18, 14, 18, 6, 3, 9),
            (19u8, 440, 18, 14, 20, 7, 4, 12),
        ] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(33);
            let mut ch = Monster::new_with_ascension("Champ", 1.0, asc, &mut rng);
            assert_eq!(ch.max_hp, exp_hp, "Champ A{asc} HP");
            let mut saw_slash = false;
            let mut saw_slap = false;
            let mut saw_stance = false;
            for _ in 0..40 {
                ch.forge_count = 0;
                ch.roll_intent(80, &mut rng);
                match ch.move_idx {
                    CHAMP_HEAVY_SLASH => {
                        assert_eq!(ch.intent_damage, exp_slash, "Champ A{asc} Heavy Slash");
                        saw_slash = true;
                    }
                    CHAMP_FACE_SLAP => {
                        assert_eq!(ch.intent_damage, exp_slap, "Champ A{asc} Face Slap");
                        saw_slap = true;
                    }
                    CHAMP_DEFENSIVE_STANCE => {
                        assert_eq!(ch.intent_block, exp_blk, "Champ A{asc} Stance block");
                        saw_stance = true;
                    }
                    _ => {}
                }
            }
            assert!(saw_slash && saw_slap && saw_stance);

            // Execute stays 10x2 across ALL ascensions
            ch.current_hp = ch.max_hp / 2 - 1;
            ch.roll_intent(80, &mut rng);
            assert_eq!(ch.move_idx, CHAMP_ANGER);
            ch.roll_intent(80, &mut rng);
            assert_eq!(ch.move_idx, CHAMP_EXECUTE);
            assert_eq!(ch.intent_damage, 10, "Champ A{asc} Execute must always be 10x2");
            assert_eq!(ch.intent_hits, 2);

            // Execution of Defensive Stance / Gloat / Anger in Game
            let deck = vec![Card::new(CardId::Strike_R, false); 6];
            let mut g = make_game_asc(deck, vec!["Champ".to_string()], 300 + asc as u64, asc);
            g.monsters[0].intent = Intent::Buff;
            g.monsters[0].move_idx = CHAMP_DEFENSIVE_STANCE;
            g.monsters[0].intent_block = exp_blk;
            g.run_monster_turn();
            assert_eq!(g.monsters[0].metallicize, exp_forge, "Champ A{asc} Metallicize");

            g.monsters[0].intent = Intent::Buff;
            g.monsters[0].move_idx = CHAMP_GLOAT;
            g.monsters[0].strength = 0;
            g.run_monster_turn();
            assert_eq!(g.monsters[0].strength, exp_str, "Champ A{asc} Gloat Str");

            g.monsters[0].phase2 = true;
            g.monsters[0].intent = Intent::Buff;
            g.monsters[0].move_idx = CHAMP_ANGER;
            g.monsters[0].strength = 0;
            g.run_monster_turn();
            assert_eq!(g.monsters[0].strength, exp_anger_str, "Champ A{asc} Anger Str");
        }
    }

    #[test]
    fn epoch16_non_attack_bypasses_flight_malleable_and_caps_overkill() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
        // 1. Byrd Flight must NOT halve non-attack (Thorns/Combust/Panache) damage or lose Flight stacks
        let mut byrd = Monster::new("Byrd", 1.0, &mut rng);
        byrd.current_hp = 30;
        byrd.block = 0;
        let flight_before = byrd.flight;
        let dealt_b = byrd.take_non_attack_damage(5, true);
        assert_eq!(dealt_b, 5);
        assert_eq!(byrd.current_hp, 25);
        assert_eq!(byrd.flight, flight_before);

        // 2. SnakePlant Malleable must NOT trigger or gain block from non-attack damage
        let mut sp = Monster::new("SnakePlant", 1.0, &mut rng);
        sp.current_hp = 70;
        sp.block = 0;
        let dealt_sp = sp.take_non_attack_damage(5, true);
        assert_eq!(dealt_sp, 5);
        assert_eq!(sp.current_hp, 65);
        assert_eq!(sp.malleable, 3);
        assert_eq!(sp.block, 0);

        // 3. Overkill damage return value is capped at prev_hp
        let mut cult = Monster::new("Cultist", 1.0, &mut rng);
        cult.current_hp = 4;
        assert_eq!(cult.take_damage(25), 4);
        assert_eq!(cult.current_hp, 0);
    }
}
