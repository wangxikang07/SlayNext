// Complete 367 Card definitions and metadata in pure Rust.
// Strictly aligned with Slay the Spire decompiled source (cards/red, green, blue, purple, colorless, curses, status, tempCards).

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum CardId {
    // ==========================================
    // 1. IRONCLAD (75 Cards)
    // ==========================================
    // Basic
    Strike_R,
    Defend_R,
    Bash,
    // Common Attacks
    Cleave,
    IronWave,
    PommelStrike,
    TwinStrike,
    HeavyBlade,
    BodySlam,
    Headbutt,
    Thunderclap,
    Clothesline,
    WildStrike,
    PerfectedStrike,
    Clash,
    Anger,
    Havoc,
    SwordBoomerang,
    // Common Skills
    ShrugItOff,
    TrueGrit,
    Warcry,
    Flex,
    Armaments,
    // Uncommon Attacks
    Uppercut,
    Carnage,
    Hemokinesis,
    Pummel,
    Dropkick,
    Rampage,
    SearingBlow,
    SeverSoul,
    Whirlwind,
    BloodForBlood,
    // Uncommon Skills
    SpotWeakness,
    Disarm,
    GhostlyArmor,
    PowerThrough,
    SecondWind,
    Entrench,
    FlameBarrier,
    DualWield,
    SeeingRed,
    BattleTrance,
    Bloodletting,
    Shockwave,
    Intimidate,
    Rage,
    InfernalBlade,
    // Uncommon Powers
    Inflame,
    Metallicize,
    Combust,
    DarkEmbrace,
    Evolve,
    FeelNoPain,
    FireBreathing,
    Rupture,
    // Rare Attacks
    Bludgeon,
    Feed,
    FiendFire,
    Immolate,
    Reaper,
    // Rare Skills
    Impervious,
    Offering,
    Exhume,
    DoubleTap,
    LimitBreak,
    // Rare Powers
    Barricade,
    DemonForm,
    Corruption,
    Juggernaut,
    Brutality,
    Berserk,

    // ==========================================
    // 2. SILENT (75 Cards)
    // ==========================================
    // Basic
    Strike_G,
    Defend_G,
    Neutralize,
    Survivor,
    // Common Attacks
    Bane,
    DaggerSpray,
    DaggerThrow,
    FlyingKnee,
    PoisonedStab,
    QuickSlash,
    Slice,
    SneakyStrike,
    SuckerPunch,
    // Common Skills
    Acrobatics,
    Backflip,
    CloakAndDagger,
    DeadlyPoison,
    Deflect,
    DodgeAndRoll,
    Outmaneuver,
    Prepared,
    BladeDance,
    // Uncommon Attacks
    AllOutAttack,
    Backstab,
    Choke,
    Dash,
    EndlessAgony,
    Eviscerate,
    Finisher,
    Flechettes,
    HeelHook,
    MasterfulStab,
    Predator,
    RiddleWithHoles,
    Skewer,
    UnderhandedStrike,
    // Uncommon Skills
    Blur,
    BouncingFlask,
    CalculatedGamble,
    Catalyst,
    CripplingPoison,
    Distraction,
    EscapePlan,
    Expertise,
    LegSweep,
    Reflex,
    Setup,
    Tactician,
    Terror,
    PiercingWail,
    // Uncommon Powers
    Accuracy,
    Caltrops,
    Footwork,
    InfiniteBlades,
    NoxiousFumes,
    WellLaidPlans,
    AThousandCuts,
    // Rare Attacks
    DieDieDie,
    GlassKnife,
    GrandFinale,
    Unload,
    // Rare Skills
    Adrenaline,
    Alchemize,
    BulletTime,
    Burst,
    CorpseExplosion,
    Doppelganger,
    Malaise,
    Nightmare,
    PhantasmalKiller,
    StormOfSteel,
    // Rare Powers
    AfterImage,
    Envenom,
    ToolsOfTheTrade,
    WraithForm,

    // ==========================================
    // 3. DEFECT (75 Cards)
    // ==========================================
    // Basic
    Strike_B,
    Defend_B,
    Zap,
    Dualcast,
    // Common Attacks
    BallLightning,
    Barrage,
    BeamCell,
    ColdSnap,
    CompileDriver,
    Claw,
    GoForTheEyes,
    Rebound,
    Streamline,
    SweepingBeam,
    // Common Skills
    Coolheaded,
    ConserveBattery,
    Hologram,
    Leap,
    SteamBarrier,
    Turbo,
    Stack,
    // Uncommon Attacks
    Blizzard,
    Bullseye,
    DoomAndGloom,
    FTL,
    GeneticAlgorithm,
    LockOn,
    Melter,
    RipAndTear,
    Scrape,
    Sunder,
    // Uncommon Skills
    Aggregate,
    AutoShields,
    BootSequence,
    Chaos,
    Chill,
    Consume,
    Darkness,
    DoubleEnergy,
    Equilibrium,
    ForceField,
    Fusion,
    Glacier,
    Overclock,
    Recycle,
    ReinforcedBody,
    Reprogram,
    Skim,
    Tempest,
    WhiteNoise,
    // Uncommon Powers
    Capacitor,
    Defragment,
    Heatsinks,
    HelloWorld,
    Loop,
    SelfRepair,
    StaticDischarge,
    Storm,
    // Rare Attacks
    AllForOne,
    CoreSurge,
    Hyperbeam,
    MeteorStrike,
    ThunderStrike,
    // Rare Skills
    Amplify,
    Fission,
    MultiCast,
    Rainbow,
    Reboot,
    Seek,
    // Rare Powers
    BiasedCognition,
    Buffer,
    CreativeAI,
    EchoForm,
    Electrodynamics,
    MachineLearning,

    // ==========================================
    // 4. WATCHER (75 Cards)
    // ==========================================
    // Basic
    Strike_P,
    Defend_P,
    Eruption,
    Vigilance,
    // Common Attacks
    BowlingBash,
    Consecrate,
    CrushJoints,
    CutThroughFate,
    EmptyFist,
    FlurryOfBlows,
    FlyingSleeves,
    FollowUp,
    JustLucky,
    SashWhip,
    // Common Skills
    Crescendo,
    EmptyBody,
    Evaluate,
    Halt,
    PressurePoints,
    Prostrate,
    Protect,
    ThirdEye,
    Tranquility,
    // Uncommon Attacks
    CarveReality,
    Conclude,
    FearNoEvil,
    ReachHeaven,
    SandsOfTime,
    SignatureMove,
    TalkToTheHand,
    Tantrum,
    Wallop,
    WaveOfTheHand,
    Weave,
    WheelKick,
    WindmillStrike,
    // Uncommon Skills
    Collect,
    DeceiveReality,
    EmptyMind,
    ForeignInfluence,
    Indignation,
    InnerPeace,
    Meditate,
    Perseverance,
    Pray,
    Sanctity,
    SimmeringFury,
    Swivel,
    Worship,
    WreathOfFlame,
    // Uncommon Powers
    BattleHymn,
    Establishment,
    Fasting,
    Foresight,
    LikeWater,
    MentalFortress,
    Nirvana,
    Study,
    Rushdown,
    Recursion,
    // Rare Attacks
    Brilliance,
    LessonLearned,
    Ragnarok,
    // Rare Skills
    Alpha,
    Blasphemy,
    ConjureBlade,
    DeusExMachina,
    Judgement,
    Omniscience,
    Scrawl,
    Vault,
    Wish,
    // Rare Powers
    DevaForm,
    Devotion,
    MasterReality,
    SpiritShield,

    // ==========================================
    // 5. COLORLESS (39 Cards)
    // ==========================================
    // Uncommon
    Apparition,
    Bite,
    Jax,
    RitualDagger,
    SadisticNature,
    Panache,
    MindBlast,
    DarkShackles,
    DeepBreath,
    Discovery,
    DramaticEntrance,
    Enlightenment,
    Finesse,
    FlashOfSteel,
    Forethought,
    GoodInstincts,
    Impatience,
    JackOfAllTrades,
    Madness,
    PanicButton,
    Purity,
    SwiftStrike,
    Trip,
    Blind,
    BandageUp,
    // Rare
    Apotheosis,
    Chrysalis,
    HandOfGreed,
    Magnetism,
    MasterOfStrategy,
    Mayhem,
    Metamorphosis,
    Panacea,
    SecretTechnique,
    SecretWeapon,
    TheBomb,
    ThinkingAhead,
    Transmutation,
    Violence,

    // ==========================================
    // 6. TEMP / GENERATED CARDS (9 Cards)
    // ==========================================
    Shiv,
    Smite,
    Safety,
    Insight,
    Miracle,
    Beta,
    Omega,
    Expunger,
    ThroughViolence,

    // ==========================================
    // 7. STATUS CARDS (5 Cards)
    // ==========================================
    Dazed,
    Wound,
    Burn,
    Slimed,
    Void,

    // ==========================================
    // 8. CURSES (14 Cards)
    // ==========================================
    AscendersBane,
    Clumsy,
    CurseOfTheBell,
    Decay,
    Doubt,
    Injury,
    Necronomicurse,
    Normality,
    Pain,
    Parasite,
    Pride,
    Regret,
    Shame,
    Writhe,

    // Fidelity Aug 2026: previously missing Ironclad cards. Appended at the
    // END of the enum so every existing card ID (and thus every encoded
    // observation) stays bit-identical for Rust/Java/ONNX parity.
    RecklessCharge,
    Sentinel,
    // fidelity13 parity: surfaced by the identity-proofed real dumps — the
    // Ironclad uncommon "Burning Pact" appeared in real starting decks but
    // fell through to Unknown (classified as Curse, wrong type flags). Appended
    // at the END per the parity rule; Java's card table mirrors this order.
    BurningPact,

    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardType {
    Attack,
    Skill,
    Power,
    Status,
    Curse,
}

impl CardId {
    pub fn from_str(name: &str) -> Self {
        let clean = name.trim_end_matches('+');
        match clean {
            // Ironclad
            "Strike_R" | "Strike" => CardId::Strike_R,
            "Defend_R" | "Defend" => CardId::Defend_R,
            "Bash" => CardId::Bash,
            "Cleave" => CardId::Cleave,
            "Iron Wave" | "IronWave" => CardId::IronWave,
            "Pommel Strike" | "PommelStrike" => CardId::PommelStrike,
            "Twin Strike" | "TwinStrike" => CardId::TwinStrike,
            "Heavy Blade" | "HeavyBlade" => CardId::HeavyBlade,
            "Body Slam" | "BodySlam" => CardId::BodySlam,
            "Headbutt" => CardId::Headbutt,
            "Thunderclap" => CardId::Thunderclap,
            "Clothesline" => CardId::Clothesline,
            "Wild Strike" | "WildStrike" => CardId::WildStrike,
            "Reckless Charge" | "RecklessCharge" => CardId::RecklessCharge,
            "Sentinel" => CardId::Sentinel,
            "Burning Pact" | "BurningPact" => CardId::BurningPact,
            "Perfected Strike" | "PerfectedStrike" => CardId::PerfectedStrike,
            "Clash" => CardId::Clash,
            "Anger" => CardId::Anger,
            "Havoc" => CardId::Havoc,
            "Sword Boomerang" | "SwordBoomerang" => CardId::SwordBoomerang,
            "Shrug It Off" | "ShrugItOff" => CardId::ShrugItOff,
            "True Grit" | "TrueGrit" => CardId::TrueGrit,
            "Warcry" => CardId::Warcry,
            "Flex" => CardId::Flex,
            "Armaments" => CardId::Armaments,
            "Uppercut" => CardId::Uppercut,
            "Carnage" => CardId::Carnage,
            "Hemokinesis" => CardId::Hemokinesis,
            "Pummel" => CardId::Pummel,
            "Dropkick" => CardId::Dropkick,
            "Rampage" => CardId::Rampage,
            "Searing Blow" | "SearingBlow" => CardId::SearingBlow,
            "Sever Soul" | "SeverSoul" => CardId::SeverSoul,
            "Whirlwind" => CardId::Whirlwind,
            "Blood for Blood" | "BloodForBlood" => CardId::BloodForBlood,
            "Spot Weakness" | "SpotWeakness" => CardId::SpotWeakness,
            "Disarm" => CardId::Disarm,
            "Ghostly Armor" | "GhostlyArmor" => CardId::GhostlyArmor,
            "Power Through" | "PowerThrough" => CardId::PowerThrough,
            "Second Wind" | "SecondWind" => CardId::SecondWind,
            "Entrench" => CardId::Entrench,
            "Flame Barrier" | "FlameBarrier" => CardId::FlameBarrier,
            "Dual Wield" | "DualWield" => CardId::DualWield,
            "Seeing Red" | "SeeingRed" => CardId::SeeingRed,
            "Battle Trance" | "BattleTrance" => CardId::BattleTrance,
            "Bloodletting" => CardId::Bloodletting,
            "Shockwave" => CardId::Shockwave,
            "Intimidate" => CardId::Intimidate,
            "Rage" => CardId::Rage,
            "Infernal Blade" | "InfernalBlade" => CardId::InfernalBlade,
            "Inflame" => CardId::Inflame,
            "Metallicize" => CardId::Metallicize,
            "Combust" => CardId::Combust,
            "Dark Embrace" | "DarkEmbrace" => CardId::DarkEmbrace,
            "Evolve" => CardId::Evolve,
            "Feel No Pain" | "FeelNoPain" => CardId::FeelNoPain,
            "Fire Breathing" | "FireBreathing" => CardId::FireBreathing,
            "Rupture" => CardId::Rupture,
            "Bludgeon" => CardId::Bludgeon,
            "Feed" => CardId::Feed,
            "Fiend Fire" | "FiendFire" => CardId::FiendFire,
            "Immolate" => CardId::Immolate,
            "Reaper" => CardId::Reaper,
            "Impervious" => CardId::Impervious,
            "Offering" => CardId::Offering,
            "Exhume" => CardId::Exhume,
            "Double Tap" | "DoubleTap" => CardId::DoubleTap,
            "Limit Break" | "LimitBreak" => CardId::LimitBreak,
            "Barricade" => CardId::Barricade,
            "Demon Form" | "DemonForm" => CardId::DemonForm,
            "Corruption" => CardId::Corruption,
            "Juggernaut" => CardId::Juggernaut,
            "Brutality" => CardId::Brutality,
            "Berserk" => CardId::Berserk,

            // Silent
            "Strike_G" => CardId::Strike_G,
            "Defend_G" => CardId::Defend_G,
            "Neutralize" => CardId::Neutralize,
            "Survivor" => CardId::Survivor,
            "Bane" => CardId::Bane,
            "Dagger Spray" | "DaggerSpray" => CardId::DaggerSpray,
            "Dagger Throw" | "DaggerThrow" => CardId::DaggerThrow,
            "Flying Knee" | "FlyingKnee" => CardId::FlyingKnee,
            "Poisoned Stab" | "PoisonedStab" => CardId::PoisonedStab,
            "Quick Slash" | "QuickSlash" => CardId::QuickSlash,
            "Slice" => CardId::Slice,
            "Sneaky Strike" | "SneakyStrike" => CardId::SneakyStrike,
            "Sucker Punch" | "SuckerPunch" => CardId::SuckerPunch,
            "Acrobatics" => CardId::Acrobatics,
            "Backflip" => CardId::Backflip,
            "Cloak And Dagger" | "CloakAndDagger" => CardId::CloakAndDagger,
            "Deadly Poison" | "DeadlyPoison" => CardId::DeadlyPoison,
            "Deflect" => CardId::Deflect,
            "Dodge and Roll" | "DodgeAndRoll" => CardId::DodgeAndRoll,
            "Outmaneuver" => CardId::Outmaneuver,
            "Prepared" => CardId::Prepared,
            "Blade Dance" | "BladeDance" => CardId::BladeDance,
            "All-Out Attack" | "AllOutAttack" => CardId::AllOutAttack,
            "Backstab" => CardId::Backstab,
            "Choke" => CardId::Choke,
            "Dash" => CardId::Dash,
            "Endless Agony" | "EndlessAgony" => CardId::EndlessAgony,
            "Eviscerate" => CardId::Eviscerate,
            "Finisher" => CardId::Finisher,
            "Flechettes" => CardId::Flechettes,
            "Heel Hook" | "HeelHook" => CardId::HeelHook,
            "Masterful Stab" | "MasterfulStab" => CardId::MasterfulStab,
            "Predator" => CardId::Predator,
            "Riddle with Holes" | "RiddleWithHoles" => CardId::RiddleWithHoles,
            "Skewer" => CardId::Skewer,
            "Blur" => CardId::Blur,
            "Bouncing Flask" | "BouncingFlask" => CardId::BouncingFlask,
            "Calculated Gamble" | "CalculatedGamble" => CardId::CalculatedGamble,
            "Catalyst" => CardId::Catalyst,
            "Crippling Poison" | "CripplingPoison" => CardId::CripplingPoison,
            "Distraction" => CardId::Distraction,
            "Escape Plan" | "EscapePlan" => CardId::EscapePlan,
            "Expertise" => CardId::Expertise,
            "Leg Sweep" | "LegSweep" => CardId::LegSweep,
            "Reflex" => CardId::Reflex,
            "Setup" => CardId::Setup,
            "Tactician" => CardId::Tactician,
            "Terror" => CardId::Terror,
            "Piercing Wail" | "PiercingWail" => CardId::PiercingWail,
            "Accuracy" => CardId::Accuracy,
            "Caltrops" => CardId::Caltrops,
            "Footwork" => CardId::Footwork,
            "Infinite Blades" | "InfiniteBlades" => CardId::InfiniteBlades,
            "Noxious Fumes" | "NoxiousFumes" => CardId::NoxiousFumes,
            "Well-Laid Plans" | "WellLaidPlans" => CardId::WellLaidPlans,
            "A Thousand Cuts" | "AThousandCuts" => CardId::AThousandCuts,
            "Die Die Die" | "DieDieDie" => CardId::DieDieDie,
            "Glass Knife" | "GlassKnife" => CardId::GlassKnife,
            "Grand Finale" | "GrandFinale" => CardId::GrandFinale,
            "Unload" => CardId::Unload,
            "Adrenaline" => CardId::Adrenaline,
            "Alchemize" => CardId::Alchemize,
            "Bullet Time" | "BulletTime" => CardId::BulletTime,
            "Burst" => CardId::Burst,
            "Corpse Explosion" | "CorpseExplosion" => CardId::CorpseExplosion,
            "Doppelganger" => CardId::Doppelganger,
            "Malaise" => CardId::Malaise,
            "Nightmare" => CardId::Nightmare,
            "Phantasmal Killer" | "PhantasmalKiller" => CardId::PhantasmalKiller,
            "Storm of Steel" | "StormOfSteel" => CardId::StormOfSteel,
            "After Image" | "AfterImage" => CardId::AfterImage,
            "Envenom" => CardId::Envenom,
            "Tools of the Trade" | "ToolsOfTheTrade" => CardId::ToolsOfTheTrade,
            "Wraith Form" | "WraithForm" => CardId::WraithForm,

            // Defect
            "Strike_B" => CardId::Strike_B,
            "Defend_B" => CardId::Defend_B,
            "Zap" => CardId::Zap,
            "Dualcast" => CardId::Dualcast,
            "Ball Lightning" | "BallLightning" => CardId::BallLightning,
            "Barrage" => CardId::Barrage,
            "Beam Cell" | "BeamCell" => CardId::BeamCell,
            "Cold Snap" | "ColdSnap" => CardId::ColdSnap,
            "Compile Driver" | "CompileDriver" => CardId::CompileDriver,
            "Claw" => CardId::Claw,
            "Go for the Eyes" | "GoForTheEyes" => CardId::GoForTheEyes,
            "Rebound" => CardId::Rebound,
            "Streamline" => CardId::Streamline,
            "Sweeping Beam" | "SweepingBeam" => CardId::SweepingBeam,
            "Coolheaded" => CardId::Coolheaded,
            "Conserve Battery" | "ConserveBattery" => CardId::ConserveBattery,
            "Hologram" => CardId::Hologram,
            "Leap" => CardId::Leap,
            "Steam Barrier" | "SteamBarrier" => CardId::SteamBarrier,
            "Turbo" => CardId::Turbo,
            "Stack" => CardId::Stack,
            "Blizzard" => CardId::Blizzard,
            "Doom and Gloom" | "DoomAndGloom" => CardId::DoomAndGloom,
            "FTL" => CardId::FTL,
            "Genetic Algorithm" | "GeneticAlgorithm" => CardId::GeneticAlgorithm,
            "Lock-On" | "LockOn" | "Lockon" => CardId::LockOn,
            "Melter" => CardId::Melter,
            "Rip and Tear" | "RipAndTear" => CardId::RipAndTear,
            "Scrape" => CardId::Scrape,
            "Sunder" => CardId::Sunder,
            "Aggregate" => CardId::Aggregate,
            "Auto-Shields" | "AutoShields" => CardId::AutoShields,
            "BootSequence" => CardId::BootSequence,
            "Chaos" => CardId::Chaos,
            "Chill" => CardId::Chill,
            "Consume" => CardId::Consume,
            "Darkness" => CardId::Darkness,
            "Double Energy" | "DoubleEnergy" => CardId::DoubleEnergy,
            "Equilibrium" => CardId::Equilibrium,
            "Force Field" | "ForceField" => CardId::ForceField,
            "Fusion" => CardId::Fusion,
            "Glacier" => CardId::Glacier,
            "Overclock" => CardId::Overclock,
            "Recycle" => CardId::Recycle,
            "Reinforced Body" | "ReinforcedBody" => CardId::ReinforcedBody,
            "Reprogram" => CardId::Reprogram,
            "Skim" => CardId::Skim,
            "Tempest" => CardId::Tempest,
            "White Noise" | "WhiteNoise" => CardId::WhiteNoise,
            "Capacitor" => CardId::Capacitor,
            "Defragment" => CardId::Defragment,
            "Heatsinks" => CardId::Heatsinks,
            "Hello World" | "HelloWorld" => CardId::HelloWorld,
            "Loop" => CardId::Loop,
            "Self Repair" | "SelfRepair" => CardId::SelfRepair,
            "Static Discharge" | "StaticDischarge" => CardId::StaticDischarge,
            "Storm" => CardId::Storm,
            "All for One" | "AllForOne" => CardId::AllForOne,
            "Core Surge" | "CoreSurge" => CardId::CoreSurge,
            "Hyperbeam" => CardId::Hyperbeam,
            "Meteor Strike" | "MeteorStrike" => CardId::MeteorStrike,
            "Thunder Strike" | "ThunderStrike" => CardId::ThunderStrike,
            "Amplify" => CardId::Amplify,
            "Fission" => CardId::Fission,
            "Multi-Cast" | "MultiCast" => CardId::MultiCast,
            "Rainbow" => CardId::Rainbow,
            "Reboot" => CardId::Reboot,
            "Seek" => CardId::Seek,
            "Biased Cognition" | "BiasedCognition" => CardId::BiasedCognition,
            "Buffer" => CardId::Buffer,
            "Creative AI" | "CreativeAI" => CardId::CreativeAI,
            "Echo Form" | "EchoForm" => CardId::EchoForm,
            "Electrodynamics" => CardId::Electrodynamics,
            "Machine Learning" | "MachineLearning" => CardId::MachineLearning,

            // Watcher
            "Strike_P" => CardId::Strike_P,
            "Defend_P" => CardId::Defend_P,
            "Eruption" => CardId::Eruption,
            "Vigilance" => CardId::Vigilance,
            "Bowling Bash" | "BowlingBash" => CardId::BowlingBash,
            "Consecrate" => CardId::Consecrate,
            "Crush Joints" | "CrushJoints" => CardId::CrushJoints,
            "Cut Through Fate" | "CutThroughFate" => CardId::CutThroughFate,
            "Empty Fist" | "EmptyFist" => CardId::EmptyFist,
            "Flurry of Blows" | "FlurryOfBlows" => CardId::FlurryOfBlows,
            "Flying Sleeves" | "FlyingSleeves" => CardId::FlyingSleeves,
            "Follow-Up" | "FollowUp" => CardId::FollowUp,
            "Just Lucky" | "JustLucky" => CardId::JustLucky,
            "Sash Whip" | "SashWhip" => CardId::SashWhip,
            "Crescendo" => CardId::Crescendo,
            "Empty Body" | "EmptyBody" => CardId::EmptyBody,
            "Evaluate" => CardId::Evaluate,
            "Halt" => CardId::Halt,
            "Pressure Points" | "PressurePoints" => CardId::PressurePoints,
            "Prostrate" => CardId::Prostrate,
            "Protect" => CardId::Protect,
            "Third Eye" | "ThirdEye" => CardId::ThirdEye,
            "Tranquility" => CardId::Tranquility,
            "Carve Reality" | "CarveReality" => CardId::CarveReality,
            "Conclude" => CardId::Conclude,
            "Fear No Evil" | "FearNoEvil" => CardId::FearNoEvil,
            "Reach Heaven" | "ReachHeaven" => CardId::ReachHeaven,
            "Sands of Time" | "SandsOfTime" => CardId::SandsOfTime,
            "Signature Move" | "SignatureMove" => CardId::SignatureMove,
            "Talk to the Hand" | "TalkToTheHand" => CardId::TalkToTheHand,
            "Tantrum" => CardId::Tantrum,
            "Wallop" => CardId::Wallop,
            "Wave of the Hand" | "WaveOfTheHand" => CardId::WaveOfTheHand,
            "Weave" => CardId::Weave,
            "Wheel Kick" | "WheelKick" => CardId::WheelKick,
            "Windmill Strike" | "WindmillStrike" => CardId::WindmillStrike,
            "Collect" => CardId::Collect,
            "Deceive Reality" | "DeceiveReality" => CardId::DeceiveReality,
            "Empty Mind" | "EmptyMind" => CardId::EmptyMind,
            "Foreign Influence" | "ForeignInfluence" => CardId::ForeignInfluence,
            "Indignation" => CardId::Indignation,
            "Inner Peace" | "InnerPeace" => CardId::InnerPeace,
            "Meditate" => CardId::Meditate,
            "Perseverance" => CardId::Perseverance,
            "Pray" => CardId::Pray,
            "Sanctity" => CardId::Sanctity,
            "Simmering Fury" | "SimmeringFury" => CardId::SimmeringFury,
            "Swivel" => CardId::Swivel,
            "Worship" => CardId::Worship,
            "Wreath of Flame" | "WreathOfFlame" => CardId::WreathOfFlame,
            "Battle Hymn" | "BattleHymn" => CardId::BattleHymn,
            "Establishment" => CardId::Establishment,
            "Fasting" => CardId::Fasting,
            "Foresight" => CardId::Foresight,
            "Like Water" | "LikeWater" => CardId::LikeWater,
            "Mental Fortress" | "MentalFortress" => CardId::MentalFortress,
            "Nirvana" => CardId::Nirvana,
            "Study" => CardId::Study,
            "Brilliance" => CardId::Brilliance,
            "Lesson Learned" | "LessonLearned" => CardId::LessonLearned,
            "Ragnarok" => CardId::Ragnarok,
            "Alpha" => CardId::Alpha,
            "Blasphemy" => CardId::Blasphemy,
            "Conjure Blade" | "ConjureBlade" => CardId::ConjureBlade,
            "Deus Ex Machina" | "DeusExMachina" => CardId::DeusExMachina,
            "Judgement" => CardId::Judgement,
            "Omniscience" => CardId::Omniscience,
            "Scrawl" => CardId::Scrawl,
            "Vault" => CardId::Vault,
            "Wish" => CardId::Wish,
            "Deva Form" | "DevaForm" => CardId::DevaForm,
            "Devotion" => CardId::Devotion,
            "Master Reality" | "MasterReality" => CardId::MasterReality,
            "Spirit Shield" | "SpiritShield" => CardId::SpiritShield,
            "Rushdown" => CardId::Rushdown,
            "Recursion" => CardId::Recursion,

            // Colorless
            "Apparition" | "Ghostly" => CardId::Apparition,
            "Bite" => CardId::Bite,
            "J.A.X." | "JAX" | "Jax" => CardId::Jax,
            "Ritual Dagger" | "RitualDagger" => CardId::RitualDagger,
            "Sadistic Nature" | "SadisticNature" => CardId::SadisticNature,
            "Panache" => CardId::Panache,
            "Mind Blast" | "MindBlast" => CardId::MindBlast,
            "Dark Shackles" | "DarkShackles" => CardId::DarkShackles,
            "Deep Breath" | "DeepBreath" => CardId::DeepBreath,
            "Discovery" => CardId::Discovery,
            "Dramatic Entrance" | "DramaticEntrance" => CardId::DramaticEntrance,
            "Enlightenment" => CardId::Enlightenment,
            "Finesse" => CardId::Finesse,
            "Flash of Steel" | "Flash Of Steel" | "FlashOfSteel" => CardId::FlashOfSteel,
            "Forethought" => CardId::Forethought,
            "Good Instincts" | "GoodInstincts" => CardId::GoodInstincts,
            "Impatience" => CardId::Impatience,
            "Jack of All Trades" | "Jack Of All Trades" | "JackOfAllTrades" => CardId::JackOfAllTrades,
            "Madness" => CardId::Madness,
            "Panic Button" | "PanicButton" => CardId::PanicButton,
            "Purity" => CardId::Purity,
            "Swift Strike" | "SwiftStrike" => CardId::SwiftStrike,
            "Trip" => CardId::Trip,
            "Blind" => CardId::Blind,
            "Bandage Up" | "BandageUp" => CardId::BandageUp,
            "Apotheosis" => CardId::Apotheosis,
            "Chrysalis" => CardId::Chrysalis,
            "Hand of Greed" | "Hand Of Greed" | "HandOfGreed" => CardId::HandOfGreed,
            "Magnetism" => CardId::Magnetism,
            "Master of Strategy" | "Master Of Strategy" | "MasterOfStrategy" => CardId::MasterOfStrategy,
            "Mayhem" => CardId::Mayhem,
            "Metamorphosis" => CardId::Metamorphosis,
            "Panacea" => CardId::Panacea,
            "Secret Technique" | "SecretTechnique" => CardId::SecretTechnique,
            "Secret Weapon" | "SecretWeapon" => CardId::SecretWeapon,
            "The Bomb" | "TheBomb" => CardId::TheBomb,
            "Thinking Ahead" | "ThinkingAhead" => CardId::ThinkingAhead,
            "Transmutation" => CardId::Transmutation,
            "Violence" => CardId::Violence,

            // Temp / Generated
            "Shiv" => CardId::Shiv,
            "Smite" => CardId::Smite,
            "Safety" => CardId::Safety,
            "Insight" => CardId::Insight,
            "Miracle" => CardId::Miracle,
            "Beta" => CardId::Beta,
            "Omega" => CardId::Omega,
            "Expunger" => CardId::Expunger,
            "Through Violence" | "ThroughViolence" => CardId::ThroughViolence,

            // Status & Curses
            "Dazed" => CardId::Dazed,
            "Wound" => CardId::Wound,
            "Burn" => CardId::Burn,
            "Slimed" => CardId::Slimed,
            "Void" => CardId::Void,
            "Ascender's Bane" | "AscendersBane" => CardId::AscendersBane,
            "Clumsy" => CardId::Clumsy,
            "Curse of the Bell" | "CurseOfTheBell" => CardId::CurseOfTheBell,
            "Decay" => CardId::Decay,
            "Doubt" => CardId::Doubt,
            "Injury" => CardId::Injury,
            "Necronomicurse" => CardId::Necronomicurse,
            "Normality" => CardId::Normality,
            "Pain" => CardId::Pain,
            "Parasite" => CardId::Parasite,
            "Pride" => CardId::Pride,
            "Regret" => CardId::Regret,
            "Shame" => CardId::Shame,
            "Writhe" => CardId::Writhe,

            _ => CardId::Unknown,
        }
    }

    pub fn card_type(&self) -> CardType {
        match self {
            // Attacks
            CardId::Strike_R | CardId::Bash | CardId::Cleave | CardId::IronWave | CardId::PommelStrike
            | CardId::TwinStrike | CardId::HeavyBlade | CardId::BodySlam | CardId::Headbutt | CardId::Thunderclap
            | CardId::RecklessCharge
            | CardId::Clothesline | CardId::WildStrike | CardId::PerfectedStrike | CardId::Clash | CardId::Anger
            | CardId::Pummel | CardId::Dropkick | CardId::Rampage | CardId::SearingBlow | CardId::SeverSoul
            | CardId::SwordBoomerang | CardId::Uppercut | CardId::Carnage | CardId::Hemokinesis
            | CardId::Whirlwind | CardId::BloodForBlood | CardId::Bludgeon | CardId::Feed | CardId::FiendFire
            | CardId::Immolate | CardId::Reaper
            | CardId::Strike_G | CardId::Neutralize | CardId::Bane | CardId::DaggerSpray | CardId::DaggerThrow
            | CardId::FlyingKnee | CardId::PoisonedStab | CardId::QuickSlash | CardId::Slice | CardId::SneakyStrike
            | CardId::SuckerPunch | CardId::AllOutAttack | CardId::Backstab | CardId::Choke | CardId::Dash
            | CardId::EndlessAgony | CardId::Eviscerate | CardId::Finisher | CardId::Flechettes | CardId::HeelHook
            | CardId::MasterfulStab | CardId::Predator | CardId::RiddleWithHoles | CardId::Skewer | CardId::DieDieDie
            | CardId::GlassKnife | CardId::GrandFinale | CardId::Unload
            | CardId::Strike_B | CardId::BallLightning | CardId::Barrage | CardId::BeamCell | CardId::ColdSnap
            | CardId::CompileDriver | CardId::Claw | CardId::GoForTheEyes | CardId::Rebound | CardId::Streamline
            | CardId::SweepingBeam | CardId::Blizzard | CardId::DoomAndGloom | CardId::FTL | CardId::GeneticAlgorithm
            | CardId::LockOn | CardId::Melter | CardId::RipAndTear | CardId::Scrape | CardId::Sunder
            | CardId::AllForOne | CardId::CoreSurge | CardId::Hyperbeam | CardId::MeteorStrike | CardId::ThunderStrike
            | CardId::Strike_P | CardId::Eruption | CardId::BowlingBash | CardId::Consecrate | CardId::CrushJoints
            | CardId::CutThroughFate | CardId::EmptyFist | CardId::FlurryOfBlows | CardId::FlyingSleeves
            | CardId::FollowUp | CardId::JustLucky | CardId::SashWhip | CardId::CarveReality | CardId::Conclude
            | CardId::FearNoEvil | CardId::ReachHeaven | CardId::SandsOfTime | CardId::SignatureMove
            | CardId::TalkToTheHand | CardId::Tantrum | CardId::Wallop | CardId::WaveOfTheHand | CardId::Weave
            | CardId::WheelKick | CardId::WindmillStrike | CardId::Brilliance | CardId::LessonLearned | CardId::Ragnarok
            | CardId::Bite | CardId::RitualDagger | CardId::MindBlast | CardId::DramaticEntrance | CardId::FlashOfSteel
            | CardId::SwiftStrike | CardId::HandOfGreed | CardId::Shiv | CardId::Smite | CardId::Expunger
            | CardId::ThroughViolence => CardType::Attack,

            // Powers
            CardId::Inflame | CardId::Metallicize | CardId::Combust | CardId::DarkEmbrace | CardId::Evolve
            | CardId::FeelNoPain | CardId::FireBreathing | CardId::Rupture | CardId::Barricade | CardId::DemonForm
            | CardId::Corruption | CardId::Juggernaut | CardId::Brutality | CardId::Berserk
            | CardId::Accuracy | CardId::Caltrops | CardId::Footwork | CardId::InfiniteBlades | CardId::NoxiousFumes
            | CardId::WellLaidPlans | CardId::AThousandCuts | CardId::AfterImage | CardId::Envenom | CardId::ToolsOfTheTrade
            | CardId::WraithForm
            | CardId::Capacitor | CardId::Defragment | CardId::Heatsinks | CardId::HelloWorld | CardId::Loop
            | CardId::SelfRepair | CardId::StaticDischarge | CardId::Storm | CardId::BiasedCognition | CardId::Buffer
            | CardId::CreativeAI | CardId::EchoForm | CardId::Electrodynamics | CardId::MachineLearning
            | CardId::BattleHymn | CardId::Establishment | CardId::Fasting | CardId::Foresight | CardId::LikeWater
            | CardId::MentalFortress | CardId::Nirvana | CardId::Study | CardId::DevaForm | CardId::Devotion
            | CardId::MasterReality
            | CardId::SadisticNature | CardId::Panache | CardId::Magnetism
            | CardId::Mayhem | CardId::Omega => CardType::Power,

            // Status
            CardId::Dazed | CardId::Wound | CardId::Burn | CardId::Slimed | CardId::Void => CardType::Status,

            // Curse
            CardId::AscendersBane | CardId::Clumsy | CardId::CurseOfTheBell | CardId::Decay | CardId::Doubt
            | CardId::Injury | CardId::Necronomicurse | CardId::Normality | CardId::Pain | CardId::Parasite
            | CardId::Pride | CardId::Regret | CardId::Shame | CardId::Writhe => CardType::Curse,

            // Everything else is Skill
            _ => CardType::Skill,
        }
    }

    pub fn cost(&self, upgraded: bool) -> i32 {
        match self {
            // 0 Cost Cards
            CardId::Clash | CardId::Anger | CardId::Warcry | CardId::Flex | CardId::BattleTrance | CardId::Bloodletting | CardId::Intimidate | CardId::Rage
            | CardId::Offering | CardId::Brutality | CardId::Berserk | CardId::RecklessCharge
            | CardId::Neutralize | CardId::Slice | CardId::Prepared | CardId::Backstab | CardId::Deflect
            | CardId::EscapePlan | CardId::Adrenaline
            | CardId::BeamCell | CardId::Claw | CardId::Turbo | CardId::FTL
            | CardId::BootSequence | CardId::Overclock | CardId::Seek | CardId::Fission
            | CardId::FlurryOfBlows | CardId::JustLucky | CardId::Prostrate
            | CardId::Finesse | CardId::FlashOfSteel | CardId::Forethought | CardId::GoodInstincts | CardId::Impatience
            | CardId::JackOfAllTrades | CardId::PanicButton | CardId::Purity | CardId::SwiftStrike
            | CardId::Trip | CardId::Blind | CardId::BandageUp | CardId::Panacea | CardId::SecretTechnique
            | CardId::SecretWeapon | CardId::ThinkingAhead
            | CardId::Jax | CardId::DarkShackles | CardId::Violence | CardId::DeepBreath | CardId::DramaticEntrance
            | CardId::SadisticNature | CardId::Panache | CardId::Enlightenment
            | CardId::Shiv | CardId::Miracle | CardId::ThroughViolence
            // fidelity12 parity (real-game dumps): Burn/Wound/Dazed/Void encode
            // cost 0 but Slimed encodes cost 1 (real costForTurn, measured).
            // Unplayable statuses: gameplay unaffected.
            | CardId::Burn | CardId::Wound | CardId::Dazed | CardId::Void => 0,

            // Unplayable status-style cards (real cost -2). Card-fidelity audit Aug 2026.
            CardId::Reflex | CardId::Tactician => -2,

            // 2 Cost Cards (card-fidelity audit Aug 2026: removed misclassified entries;
            // BowlingBash/DaggerSpray/DeceiveReality/DieDieDie/GlassKnife/Hemokinesis/
            // Safety/Smite/WaveOfTheHand are real cost 1, Sunder/Ragnarok/CreativeAI are 3,
            // ThroughViolence is 0, MeteorStrike is 5)
            CardId::Bash | CardId::HeavyBlade | CardId::Clothesline | CardId::PerfectedStrike | CardId::Uppercut
            | CardId::Carnage | CardId::SearingBlow | CardId::SeverSoul | CardId::FlameBarrier
            | CardId::Shockwave | CardId::FiendFire | CardId::Immolate | CardId::Reaper | CardId::Impervious
            | CardId::Juggernaut | CardId::Dash | CardId::Choke | CardId::RiddleWithHoles
            | CardId::BouncingFlask | CardId::CripplingPoison | CardId::LegSweep
            | CardId::CorpseExplosion | CardId::DoomAndGloom | CardId::Glacier
            | CardId::Electrodynamics | CardId::Hyperbeam | CardId::Wallop
            | CardId::WheelKick | CardId::WindmillStrike
            | CardId::Worship | CardId::HandOfGreed | CardId::TheBomb
            | CardId::Chrysalis | CardId::Metamorphosis => 2,

            // 3 Cost Cards
            CardId::Bludgeon | CardId::DemonForm | CardId::BulletTime | CardId::EchoForm
            | CardId::Vault | CardId::DevaForm | CardId::CreativeAI | CardId::Ragnarok | CardId::Sunder => 3,

            // 5 Cost Cards
            CardId::MeteorStrike => 5,

            // X Cost Cards
            CardId::Whirlwind | CardId::Skewer | CardId::Doppelganger | CardId::Malaise | CardId::Tempest
            | CardId::ReinforcedBody | CardId::MultiCast | CardId::Collect | CardId::Transmutation => -1,

            // Variable upgrade cost cards
            CardId::BodySlam => if upgraded { 0 } else { 1 },
            CardId::SeeingRed => if upgraded { 0 } else { 1 },
            CardId::Havoc => if upgraded { 0 } else { 1 },
            CardId::Entrench => if upgraded { 1 } else { 2 },
            CardId::InfernalBlade => if upgraded { 0 } else { 1 },
            CardId::DarkEmbrace => if upgraded { 1 } else { 2 },
            CardId::Exhume => if upgraded { 0 } else { 1 },
            CardId::Barricade => if upgraded { 2 } else { 3 },
            CardId::Corruption => if upgraded { 2 } else { 3 },
            CardId::Apotheosis => if upgraded { 1 } else { 2 },
            CardId::MindBlast => if upgraded { 1 } else { 2 },
            CardId::BloodForBlood => if upgraded { 3 } else { 4 },
            // Card-fidelity audit Aug 2026: Dualcast is base 1, upgrades to 0; Madness upgrades to 0.
            CardId::Dualcast => if upgraded { 0 } else { 1 },
            CardId::Madness => if upgraded { 0 } else { 1 },
            CardId::Magnetism | CardId::Mayhem => if upgraded { 1 } else { 2 },

            // Default 1 Cost
            _ => 1,
        }
    }

    pub fn is_target_required(&self, upgraded: bool) -> bool {
        if upgraded && matches!(self, CardId::Blind | CardId::Trip) {
            return false;
        }
        matches!(
            self,
            CardId::Strike_R | CardId::Bash | CardId::IronWave | CardId::PommelStrike | CardId::TwinStrike
            | CardId::RecklessCharge
            | CardId::HeavyBlade | CardId::BodySlam | CardId::Headbutt | CardId::Clothesline | CardId::WildStrike
            | CardId::PerfectedStrike | CardId::Clash | CardId::Anger | CardId::Uppercut | CardId::Carnage
            | CardId::Hemokinesis | CardId::Pummel | CardId::Dropkick | CardId::Rampage | CardId::SearingBlow
            | CardId::SeverSoul | CardId::BloodForBlood | CardId::SpotWeakness | CardId::Disarm | CardId::Bludgeon
            | CardId::Feed | CardId::FiendFire
            | CardId::Strike_G | CardId::Neutralize | CardId::Bane | CardId::DaggerThrow | CardId::FlyingKnee
            | CardId::PoisonedStab | CardId::QuickSlash | CardId::Slice | CardId::SneakyStrike | CardId::SuckerPunch
            | CardId::Backstab | CardId::Choke | CardId::Dash | CardId::Eviscerate | CardId::Finisher | CardId::Flechettes
            | CardId::HeelHook | CardId::MasterfulStab | CardId::Predator | CardId::RiddleWithHoles | CardId::Skewer
            | CardId::GlassKnife | CardId::DeadlyPoison | CardId::Catalyst | CardId::CripplingPoison | CardId::Terror
            | CardId::CorpseExplosion | CardId::Malaise
            | CardId::Strike_B | CardId::BallLightning | CardId::BeamCell | CardId::ColdSnap | CardId::CompileDriver
            | CardId::Claw | CardId::GoForTheEyes | CardId::Rebound | CardId::Streamline | CardId::Bullseye | CardId::LockOn
            | CardId::Melter | CardId::Sunder | CardId::CoreSurge | CardId::Darkness
            | CardId::Strike_P | CardId::Eruption | CardId::BowlingBash | CardId::CrushJoints | CardId::CutThroughFate
            | CardId::EmptyFist | CardId::FlyingSleeves | CardId::FollowUp | CardId::SashWhip | CardId::FearNoEvil
            | CardId::ReachHeaven | CardId::SandsOfTime | CardId::SignatureMove | CardId::TalkToTheHand | CardId::Tantrum
            | CardId::Wallop | CardId::WaveOfTheHand | CardId::WheelKick | CardId::WindmillStrike | CardId::LessonLearned
            | CardId::Judgement
            | CardId::Bite | CardId::RitualDagger | CardId::MindBlast | CardId::FlashOfSteel | CardId::SwiftStrike | CardId::HandOfGreed
            | CardId::Blind | CardId::Trip | CardId::DarkShackles | CardId::Smite | CardId::Expunger | CardId::ThroughViolence
        )
    }

    pub fn exhausts(&self, upgraded: bool) -> bool {
        matches!(
            self,
            CardId::Havoc | CardId::Warcry | CardId::Pummel | CardId::Disarm
            | CardId::Shockwave | CardId::Intimidate | CardId::InfernalBlade | CardId::Feed | CardId::FiendFire
            | CardId::Impervious | CardId::Offering | CardId::Exhume
            // Card-effect audit: SeeingRed/BandageUp/Madness exhaust; ThinkingAhead+ does not exhaust.
            | CardId::SeeingRed | CardId::BandageUp | CardId::Madness
            | CardId::Backstab | CardId::EndlessAgony | CardId::BladeDance | CardId::CloakAndDagger | CardId::Catalyst
            | CardId::Distraction | CardId::Terror | CardId::PiercingWail | CardId::DieDieDie | CardId::Adrenaline
            | CardId::Alchemize | CardId::Burst | CardId::CorpseExplosion | CardId::Doppelganger | CardId::Malaise
            | CardId::Nightmare | CardId::PhantasmalKiller | CardId::StormOfSteel
            | CardId::BootSequence | CardId::Chill | CardId::Fusion | CardId::GeneticAlgorithm | CardId::Overclock
            | CardId::Recycle | CardId::Tempest | CardId::WhiteNoise | CardId::CoreSurge | CardId::Hyperbeam
            | CardId::Amplify | CardId::Fission | CardId::Rainbow | CardId::Reboot | CardId::Seek
            | CardId::Crescendo | CardId::Tranquility | CardId::CarveReality | CardId::DeceiveReality | CardId::ForeignInfluence
            | CardId::Meditate | CardId::Pray | CardId::WreathOfFlame | CardId::LessonLearned | CardId::Alpha | CardId::Blasphemy
            | CardId::ConjureBlade | CardId::DeusExMachina | CardId::Judgement | CardId::Omniscience | CardId::Scrawl | CardId::Vault | CardId::Wish
            | CardId::Apparition | CardId::RitualDagger | CardId::Apotheosis | CardId::MasterOfStrategy
            | CardId::DramaticEntrance | CardId::Purity | CardId::PanicButton | CardId::Chrysalis
            | CardId::Metamorphosis | CardId::Panacea | CardId::Transmutation | CardId::JackOfAllTrades
            | CardId::Violence | CardId::Shiv | CardId::Smite | CardId::Safety | CardId::Insight | CardId::Miracle | CardId::ThroughViolence
            | CardId::Dazed | CardId::Slimed | CardId::Void
            | CardId::Reaper | CardId::DarkShackles
        ) || (matches!(self, CardId::LimitBreak | CardId::SecretTechnique | CardId::SecretWeapon | CardId::Discovery | CardId::ThinkingAhead) && !upgraded)
    }

    pub fn is_ethereal(&self, upgraded: bool) -> bool {
        matches!(
            self,
            CardId::Dazed | CardId::Void | CardId::Carnage | CardId::GhostlyArmor | CardId::AscendersBane | CardId::Clumsy
        ) || (matches!(self, CardId::EchoForm | CardId::Apparition) && !upgraded)
    }

    /// Whether this card triggers card draw when played (Break-on-Draw indicator).
    pub fn has_draw_effect(&self) -> bool {
        matches!(
            self,
            CardId::PommelStrike
                | CardId::ShrugItOff
                | CardId::BattleTrance
                | CardId::Offering
                | CardId::Warcry
                | CardId::BurningPact
                | CardId::Dropkick
                | CardId::Finesse
                | CardId::FlashOfSteel
                | CardId::MasterOfStrategy
                | CardId::Impatience
                | CardId::ThinkingAhead
                | CardId::SecretTechnique
                | CardId::SecretWeapon
                | CardId::DeepBreath
                | CardId::Violence
                | CardId::QuickSlash
                | CardId::Prepared
                | CardId::Acrobatics
                | CardId::Backflip
                | CardId::CalculatedGamble
                | CardId::Expertise
                | CardId::Predator
                | CardId::Adrenaline
                | CardId::CompileDriver
                | CardId::Coolheaded
                | CardId::Skim
                | CardId::SweepingBeam
                | CardId::FTL
                | CardId::Overclock
                | CardId::Fission
                | CardId::Reboot
                | CardId::CutThroughFate
                | CardId::EmptyMind
                | CardId::Evaluate
                | CardId::InnerPeace
                | CardId::Rushdown
                | CardId::Sanctity
                | CardId::Study
                | CardId::WheelKick
                | CardId::Scrawl
                | CardId::Insight
        )
    }

    /// Whether this card generates random or unknown cards into hand/draw/discard pile.
    pub fn generates_card(&self) -> bool {
        matches!(
            self,
            CardId::InfernalBlade
                | CardId::Discovery
                | CardId::Distraction
                | CardId::WhiteNoise
                | CardId::ForeignInfluence
                | CardId::JackOfAllTrades
                | CardId::Transmutation
                | CardId::Chrysalis
                | CardId::Metamorphosis
                | CardId::HelloWorld
                | CardId::CreativeAI
                | CardId::Magnetism
        )
    }

    /// Whether this card carries `CardTags.STRIKE` (for Strike Dummy).
    #[inline]
    pub fn is_strike_card(&self) -> bool {
        matches!(
            self,
            CardId::Strike_R
                | CardId::Strike_G
                | CardId::Strike_B
                | CardId::Strike_P
                | CardId::PerfectedStrike
                | CardId::PommelStrike
                | CardId::TwinStrike
                | CardId::WildStrike
                | CardId::SwiftStrike
                | CardId::SneakyStrike
                | CardId::MeteorStrike
                | CardId::ThunderStrike
                | CardId::WindmillStrike
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Card {
    pub id: CardId,
    pub upgraded: bool,
    /// Number of upgrades applied (`0` = unupgraded, `1` = `+`, `N` = `SearingBlow+N`).
    pub upgrade_count: u8,
    /// Per-turn cost override (`Snecko` / `MummifiedHand` / `Discovery` / `LiquidMemories` / live `costForTurn`).
    pub cost_override: Option<i32>,
    /// Combat-long cost override (`Madness` -> 0, `Enlightenment+` -> 1, `Chrysalis`/`Metamorphosis` -> 0).
    pub combat_cost_override: Option<i8>,
    /// Free for next play only (`Forethought` -> 0 until played).
    pub free_once: bool,
}

const _: () = assert!(std::mem::size_of::<Card>() <= 16);

impl Card {
    pub fn new(id: CardId, upgraded: bool) -> Self {
        Self {
            id,
            upgraded,
            upgrade_count: if upgraded { 1 } else { 0 },
            cost_override: None,
            combat_cost_override: None,
            free_once: false,
        }
    }

    pub fn new_with_upgrades(id: CardId, upgrade_count: u8) -> Self {
        Self {
            id,
            upgraded: upgrade_count > 0,
            upgrade_count,
            cost_override: None,
            combat_cost_override: None,
            free_once: false,
        }
    }

    /// Applies one upgrade to this card (supports repeatable `SearingBlow+N` scaling).
    #[inline]
    pub fn upgrade(&mut self) {
        if self.id == CardId::SearingBlow {
            self.upgrade_count = self.upgrade_count.saturating_add(1);
            self.upgraded = self.upgrade_count > 0;
        } else {
            self.upgraded = true;
            if self.upgrade_count == 0 {
                self.upgrade_count = 1;
            }
        }
    }

    /// Computes base damage for `CardId::SearingBlow` (`12 + n * (n + 7) / 2`).
    #[inline]
    pub fn searing_blow_damage(&self) -> i32 {
        let n = (if self.upgraded && self.upgrade_count == 0 { 1 } else { self.upgrade_count }) as i32;
        12 + n * (n + 7) / 2
    }

    /// Effective cost: `free_once` -> 0, else live/per-turn `cost_override`,
    /// else combat-long `combat_cost_override`, else table cost. Negative = X-cost, preserved.
    pub fn eff_cost(&self) -> i32 {
        if self.free_once {
            0
        } else if let Some(c) = self.cost_override {
            c
        } else if let Some(cc) = self.combat_cost_override {
            cc as i32
        } else {
            self.id.cost(self.upgraded)
        }
    }

    /// Whether this card can be smithed/upgraded.
    /// In Slay the Spire, already-upgraded cards (except `SearingBlow`), Status cards
    /// (Wound/Dazed/Slimed/Void), and Curse cards cannot be upgraded at campfires.
    pub fn can_upgrade(&self) -> bool {
        if self.id == CardId::SearingBlow {
            return self.upgrade_count < u8::MAX;
        }
        if self.upgraded {
            return false;
        }
        match self.id.card_type() {
            CardType::Curse | CardType::Status => false,
            _ => true,
        }
    }

    pub fn name(&self) -> String {
        if self.upgrade_count > 1 {
            format!("{:?}+{}", self.id, self.upgrade_count)
        } else if self.upgraded {
            format!("{:?}+", self.id)
        } else {
            format!("{:?}", self.id)
        }
    }
}

/// Canonically sorts a card slice by all `Card` fields so subsequent determinization
/// shuffles depend solely on the multiset of cards rather than hidden pile order.
#[inline]
pub fn canonical_sort_cards(cards: &mut [Card]) {
    cards.sort_unstable_by_key(|c| {
        (
            c.id as u16,
            c.upgraded,
            c.upgrade_count,
            c.cost_override,
            c.combat_cost_override,
            c.free_once,
        )
    });
}
