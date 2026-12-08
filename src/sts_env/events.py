"""Game events for the full-run environment.

Each event has: options (list of choice labels) and effects (list of effect
functions applied when the choice is made). Effects mutate the FullRunEnv.

Ported from decompiled/com/megacrit/cardcrawl/events/*.java.
"""
from __future__ import annotations

from typing import Callable, Dict, List


class GameEvent:
    def __init__(self, name: str, options: List[str],
                 effects: List[Callable], repeatable: bool = True):
        self.name = name
        self.options = options
        self.effects = effects
        self.repeatable = repeatable


def heal_pct(env, pct: float):
    """Heal pct of max hp."""
    env.player.heal(int(env.player.max_hp * pct))


def gain_gold(env, amt: int):
    env.gold += amt


def lose_hp_pct(env, pct: float):
    env.player.current_hp = max(0, env.player.current_hp - int(env.player.max_hp * pct))


def lose_hp_flat(env, amt: int):
    env.player.current_hp = max(0, env.player.current_hp - amt)


def gain_maxhp(env, amt: int):
    env.player.max_hp += amt
    env.player.current_hp += amt


def upgrade_random_card(env, n: int = 1):
    up = [c for c in env.master_deck if not c.upgraded]
    for _ in range(min(n, len(up))):
        if up:
            env.rng.choice(up).upgrade()


def remove_random_card(env, n: int = 1):
    for _ in range(min(n, len(env.master_deck))):
        if env.master_deck:
            env.master_deck.pop(env.rng.randrange(len(env.master_deck)))


def add_random_card(env):
    cid = env.rng.choice(env.card_pool)
    env.master_deck.append(env._make_card(cid))


def transform_random_card(env):
    if env.master_deck:
        env.master_deck.pop(env.rng.randrange(len(env.master_deck)))
        add_random_card(env)


def gain_relic(env, relic_id: str):
    from .relics import create_relic
    try:
        r = create_relic(relic_id, env.player)
        env.player.relics.append(r)
        return True
    except KeyError:
        return False


def add_potion(env, pid: str = None):
    if pid is None:
        pid = env.rng.choice(env.potion_pool)
    slot = env._empty_potion_slot()
    if slot is not None:
        env.player.potions[slot] = pid


def heal_flat(env, amt: int):
    env.player.heal(amt)


def lose_gold(env, amt: int):
    env.gold = max(0, env.gold - amt)


def lose_maxhp(env, amt: int):
    """Decrease max hp (and current hp if it would exceed new max)."""
    env.player.max_hp = max(1, env.player.max_hp - amt)
    env.player.current_hp = min(env.player.current_hp, env.player.max_hp)


def add_curse(env, curse_id: str):
    """Add a curse card to the deck. Falls back to a generic curse if not
    implemented in the card registry (curses have no combat effect)."""
    try:
        card = env._make_card(curse_id)
    except (KeyError, AttributeError):
        from .card import AbstractCard, CardColor, CardRarity, CardTarget, CardType
        class _Curse(AbstractCard):
            card_id = curse_id
            name = curse_id
            type = CardType.CURSE
            target = CardTarget.NONE
            rarity = CardRarity.CURSE
            color = CardColor.CURSE
            cost = -2
            def use(self, player, target):
                pass
            def upgrade(self):
                pass
            def make_copy(self):
                return _Curse()
        card = _Curse()
    env.master_deck.append(card)


def gain_random_relic(env):
    """Gain a random relic from the env's relic pool (tier weighted like game)."""
    from .relics import create_relic
    pools = [
        ("common", getattr(env, "relic_pool_common", [])),
        ("uncommon", getattr(env, "relic_pool_uncommon", [])),
        ("rare", getattr(env, "relic_pool_rare", [])),
    ]
    roll = env.rng.random()
    if roll < 0.5:
        tier = "common"
    elif roll < 0.85:
        tier = "uncommon"
    else:
        tier = "rare"
    candidates = next((c for name, c in pools if name == tier), [])
    if not candidates:
        candidates = getattr(env, "relic_pool_common", []) or getattr(env, "relic_pool_uncommon", [])
    if not candidates:
        return None
    rid = env.rng.choice(candidates)
    try:
        r = create_relic(rid, env.player)
        env.player.relics.append(r)
        return r
    except KeyError:
        return None


# =======================================================================
#  Act 1 (Exordium) events — ported from decompiled exordium/*.java
# =======================================================================

def _asc(env):
    return getattr(env, "ascension", 0)


def _big_fish_box(env):
    # Box: 10% hp loss + 25 gold (faithful to the task spec; note decompiled
    # upstream later migrated this to "add a curse + random relic")
    lose_hp_pct(env, 0.10)
    gain_gold(env, 25)


def _cleric_heal(env):
    # 35 gold -> heal 25% max hp
    if env.gold >= 35:
        env.gold -= 35
        heal_pct(env, 0.25)


def _cleric_purify(env):
    # 50 gold -> remove a card (75 gold at ascension 15+)
    cost = 75 if _asc(env) >= 15 else 50
    if env.gold >= cost:
        env.gold -= cost
        remove_random_card(env, 1)


def _golden_idol_take(env):
    # Take the idol: gain Golden Idol relic
    gain_relic(env, "GoldenIdol")


def _golden_idol_boulder(env):
    # Idol is a boulder: lose 25% max hp (35% at a15)
    pct = 0.35 if _asc(env) >= 15 else 0.25
    lose_hp_pct(env, pct)


def _golden_idol_flat(env):
    # Flatten idol: lose 8% max hp (10% at a15, min 1)
    pct = 0.10 if _asc(env) >= 15 else 0.08
    amt = max(1, int(env.player.max_hp * pct))
    lose_maxhp(env, amt)


def _golden_wing_purge(env):
    # Take 7 damage, then remove a card
    lose_hp_flat(env, 7)
    remove_random_card(env, 1)


def _golden_wing_smash(env):
    # Requires a card that deals >=10 damage; gain 50-80 gold
    gain_gold(env, env.rng.randint(50, 80))


def _goop_gather(env):
    # Take 11 damage, gain 75 gold
    lose_hp_flat(env, 11)
    gain_gold(env, 75)


def _goop_leave(env):
    # Lose some gold (20-50, or 35-75 at a15)
    lo = 35 if _asc(env) >= 15 else 20
    hi = 75 if _asc(env) >= 15 else 50
    amt = min(env.gold, env.rng.randint(lo, hi))
    lose_gold(env, amt)


def _living_wall_forget(env):
    remove_random_card(env, 1)


def _living_wall_change(env):
    transform_random_card(env)


def _living_wall_grow(env):
    upgrade_random_card(env, 1)


def _mushrooms_eat(env):
    # Heal 25% max hp, gain a Parasite curse
    heal_pct(env, 0.25)
    add_curse(env, "Parasite")


def _scrap_ooze_search(env):
    # Take increasing damage each search; chance to find a relic
    dmg = 5 if _asc(env) >= 15 else 3
    # Track search count on the env for damage ramp + chance ramp
    count = getattr(env, "_scrap_ooze_searches", 0)
    count += 1
    env._scrap_ooze_searches = count
    actual_dmg = dmg + (count - 1)  # damage ramps +1 per search
    lose_hp_flat(env, actual_dmg)

    chance = 25 + 10 * (count - 1)  # relic chance ramps +10% per search
    if env.rng.random() * 100 < chance:
        gain_random_relic(env)
        env._scrap_ooze_searches = 0


def _shining_light_enter(env):
    # Lose 20% max hp (30% at a15), upgrade up to 2 random cards
    pct = 0.30 if _asc(env) >= 15 else 0.20
    lose_hp_pct(env, pct)
    upgrade_random_card(env, 2)


def _sssserpent_agree(env):
    # Gain 175 gold (150 at a15), add a Doubt curse
    gold = 150 if _asc(env) >= 15 else 175
    gain_gold(env, gold)
    add_curse(env, "Doubt")


def _build_exordium_events() -> Dict[str, GameEvent]:
    events = {}

    # Big Fish: banana heal 1/3, donut +5 max hp, box -10% hp +25g
    events["BigFish"] = GameEvent(
        "Big Fish",
        ["Eat Banana", "Eat Donut", "Open Box"],
        [
            lambda env: heal_pct(env, 1 / 3),
            lambda env: gain_maxhp(env, 5),
            _big_fish_box,
        ],
    )

    # The Cleric
    events["Cleric"] = GameEvent(
        "The Cleric",
        ["Heal (35g)", "Purify (50g)", "Leave"],
        [_cleric_heal, _cleric_purify, lambda env: None],
    )

    # Dead Adventurer — multi-search gamble; collapsed to a single decision
    events["DeadAdventurer"] = GameEvent(
        "Dead Adventurer",
        ["Search", "Take Gold and Search (risky)", "Escape"],
        [
            lambda env: None,  # search body: no immediate reward in simplified model
            lambda env: gain_gold(env, 30),
            lambda env: None,
        ],
    )

    # Golden Idol — multi-stage: take idol then choose penalty
    events["GoldenIdolEvent"] = GameEvent(
        "Golden Idol",
        ["Take Idol", "Leave"],
        [_golden_idol_take, lambda env: None],
    )

    # Golden Wing
    events["GoldenWing"] = GameEvent(
        "Golden Wing",
        ["Take 7 damage, remove a card", "Smash (needs 10+ dmg card): 50-80g", "Leave"],
        [_golden_wing_purge, _golden_wing_smash, lambda env: None],
    )

    # World of Goop
    events["GoopPuddle"] = GameEvent(
        "World of Goop",
        ["Gather Gold (take 11 dmg, +75g)", "Leave (lose some gold)"],
        [_goop_gather, _goop_leave],
    )

    # Living Wall
    events["LivingWall"] = GameEvent(
        "Living Wall",
        ["Forget (remove a card)", "Change (transform a card)", "Grow (upgrade a card)"],
        [_living_wall_forget, _living_wall_change, _living_wall_grow],
    )

    # Mushrooms
    events["Mushrooms"] = GameEvent(
        "Mushrooms",
        ["Fight", "Eat Mushrooms (heal 25%, gain Parasite)"],
        [lambda env: None, _mushrooms_eat],
    )

    # Scrap Ooze
    events["ScrapOoze"] = GameEvent(
        "Scrap Ooze",
        ["Reach in (take dmg, chance for relic)", "Leave"],
        [_scrap_ooze_search, lambda env: None],
    )

    # Shining Light
    events["ShiningLight"] = GameEvent(
        "Shining Light",
        ["Enter Light (lose 20% hp, upgrade 2 cards)", "Leave"],
        [_shining_light_enter, lambda env: None],
    )

    # Sssserpent (Liars Game)
    events["Sssserpent"] = GameEvent(
        "Liars Game",
        ["Agree (gain 175g, gain Doubt)", "Leave"],
        [_sssserpent_agree, lambda env: None],
    )

    return events


EXORDIUM_EVENTS = _build_exordium_events()


# =======================================================================
#  Act 2 (City) events — ported from decompiled city/*.java
# =======================================================================

def _obtain_card(env, card_id: str, n: int = 1):
    """Obtain `n` copies of a card by id. Falls back to a generic placeholder
    card if the id is not in the (limited) ironclad card registry — these
    special colorless/curse cards have no combat effect in the simplified
    model, but keep deck composition accurate (e.g. Apparition, Bite, J.A.X.)."""
    from .card import AbstractCard, CardColor, CardRarity, CardTarget, CardType
    for _ in range(n):
        try:
            card = env._make_card(card_id)
        except Exception:
            cid = card_id
            class _Special(AbstractCard):
                card_id = cid
                name = cid
                type = CardType.SKILL
                target = CardTarget.NONE
                rarity = CardRarity.SPECIAL
                color = CardColor.COLORLESS
                cost = 1
                def use(self, player, target):
                    pass
                def upgrade(self):
                    pass
                def make_copy(self):
                    return _Special()
            card = _Special()
        env.master_deck.append(card)


def _remove_starting_strikes(env):
    """Remove all cards tagged STARTER_STRIKE (Vampires' replace attacks)."""
    env.master_deck[:] = [c for c in env.master_deck
                          if getattr(c, "card_id", "") != "Strike_R"]


# ----- Addict -----

def _addict_buy(env):
    # 85 gold -> random relic (any tier)
    if env.gold >= 85:
        env.gold -= 85
        gain_random_relic(env)


def _addict_steal(env):
    # steal a relic: no gold cost, but add a Shame curse
    add_curse(env, "Shame")
    gain_random_relic(env)


# ----- Back to Basics -----

def _back_to_basics_elegance(env):
    # remove a card
    remove_random_card(env, 1)


def _back_to_basics_simplicity(env):
    # upgrade all starter Strike and Defend cards
    for c in env.master_deck:
        cid = getattr(c, "card_id", "")
        if cid in ("Strike_R", "Defend_R") and not c.upgraded:
            c.upgrade()


# ----- Beggar -----

def _beggar_give(env):
    # 75 gold -> remove a card
    if env.gold >= 75:
        env.gold -= 75
        remove_random_card(env, 1)


# ----- Colosseum -----

def _colosseum_fight(env):
    # First battle: "Colosseum Slavers" (simplified to SlaverBlue/SlaverRed)
    env._start_battle("SlaverRed")


def _colosseum_nobs(env):
    # Second elite battle: "Colosseum Nobs" (rare relic + uncommon + 100g)
    env._start_battle("GremlinNob", elite=True)


def _colosseum_flee(env):
    # flee from the second battle; leave with the first fight's rewards only
    env.phase = env.PHASE_MAP


# ----- Cursed Tome -----

def _cursed_tome_take(env):
    # reading through costs 1+2+3+final damage; final = 10 (15 at a15)
    final = 15 if _asc(env) >= 15 else 10
    lose_hp_flat(env, 1 + 2 + 3 + final)
    # obtain a random book relic (Necronomicon / Enchiridion / Nilry's Codex)
    gain_relic(env, env.rng.choice(["Necronomicon", "Enchiridion", "NilrysCodex"]))


def _cursed_tome_stop(env):
    # stop reading early: take 1+2+3+3 damage, no book
    lose_hp_flat(env, 1 + 2 + 3 + 3)


# ----- Drug Dealer -----

def _drug_dealer_jax(env):
    # obtain J.A.X. colorless attack
    _obtain_card(env, "J.A.X.")


def _drug_dealer_transform(env):
    # transform 2 cards
    transform_random_card(env)
    transform_random_card(env)


def _drug_dealer_mutagen(env):
    # gain Mutagenic Strength relic
    gain_relic(env, "MutagenicStrength")


# ----- Forgotten Altar -----

def _forgotten_altar_idol(env):
    # if you have Golden Idol, swap it for Bloody Idol
    # (simplified: gain Bloody Idol; losing Golden Idol is cosmetic here)
    gain_relic(env, "BloodyIdol")


def _forgotten_altar_shed(env):
    # gain 5 max hp, lose 25% (35% at a15) current hp
    hp_loss = int(env.player.max_hp * (0.35 if _asc(env) >= 15 else 0.25))
    gain_maxhp(env, 5)
    lose_hp_flat(env, hp_loss)


def _forgotten_altar_smash(env):
    # add a Decay curse
    add_curse(env, "Decay")


# ----- Ghosts -----

def _ghosts_accept(env):
    # lose 50% max hp (ceil, capped at max-1), gain 5 (3 at a15) Apparitions
    hp_loss = max(1, int((env.player.max_hp * 0.5) + 0.999999))
    hp_loss = min(hp_loss, env.player.max_hp - 1)
    amount = 3 if _asc(env) >= 15 else 5
    lose_maxhp(env, hp_loss)
    _obtain_card(env, "Apparition", amount)


# ----- Knowing Skull -----

def _skull_gold(env):
    lose_hp_flat(env, 6)
    gain_gold(env, 90)


def _skull_potion(env):
    lose_hp_flat(env, 6)
    add_potion(env)


def _skull_card(env):
    lose_hp_flat(env, 6)
    add_random_card(env)


def _skull_leave(env):
    lose_hp_flat(env, 6)


# ----- Masked Bandits -----

def _masked_bandits_pay(env):
    # lose all gold
    env.gold = 0


def _masked_bandits_fight(env):
    # fight the bandits; Red Mask relic reward
    env._start_battle("Mugger")


# ----- Nest -----

def _nest_steal(env):
    # gain gold: 99 (50 at a15)
    gain_gold(env, 50 if _asc(env) >= 15 else 99)


def _nest_cult(env):
    # take 6 damage, gain Ritual Dagger
    lose_hp_flat(env, 6)
    _obtain_card(env, "RitualDagger")


# ----- The Joust -----

def _joust_bet_murderer(env):
    # bet 50 gold on Murderer (owner wins 30% chance)
    if env.gold < 50:
        return
    env.gold -= 50
    if env.rng.random() < 0.3:
        # owner wins -> lose the bet
        pass
    else:
        # murderer wins -> win 100
        gain_gold(env, 100)


def _joust_bet_owner(env):
    # bet 50 gold on Owner
    if env.gold < 50:
        return
    env.gold -= 50
    if env.rng.random() < 0.3:
        # owner wins -> win 250
        gain_gold(env, 250)
    else:
        # murderer wins -> lose the bet
        pass


# ----- The Library -----

def _library_read(env):
    # add a random card (simplified from 20-card picker)
    add_random_card(env)


def _library_sleep(env):
    # heal 33% max hp (20% at a15)
    pct = 0.20 if _asc(env) >= 15 else 0.33
    heal_pct(env, pct)


# ----- The Mausoleum -----

def _mausoleum_open(env):
    # open coffin: 50% (100% at a15) get Writhe curse; always random relic
    if _asc(env) >= 15 or env.rng.random() < 0.5:
        add_curse(env, "Writhe")
    gain_random_relic(env)


# ----- Vampires -----

def _vampires_accept(env):
    # lose 30% max hp, replace starter Strikes with 5 Bites
    hp_loss = max(1, int((env.player.max_hp * 0.3) + 0.999999))
    hp_loss = min(hp_loss, env.player.max_hp - 1)
    lose_maxhp(env, hp_loss)
    _remove_starting_strikes(env)
    _obtain_card(env, "Bite", 5)


def _vampires_vial(env):
    # if you have Blood Vial, lose it instead of max hp; replace Strikes
    env.player.relics = [r for r in env.player.relics
                         if getattr(r, "relic_id", "") != "BloodVial"]
    _remove_starting_strikes(env)
    _obtain_card(env, "Bite", 5)


def _build_city_events() -> Dict[str, GameEvent]:
    events = {}

    events["Addict"] = GameEvent(
        "The Addict",
        ["Buy Relic (85g)", "Steal Relic (gain Shame)", "Leave"],
        [_addict_buy, _addict_steal, lambda env: None],
    )

    events["BackToBasics"] = GameEvent(
        "Back to Basics",
        ["Elegance (remove a card)", "Simplicity (upgrade Strikes/Defends)"],
        [_back_to_basics_elegance, _back_to_basics_simplicity],
    )

    events["Beggar"] = GameEvent(
        "Beggar",
        ["Give 75g (remove a card)", "Leave"],
        [_beggar_give, lambda env: None],
    )

    events["Colosseum"] = GameEvent(
        "The Colosseum",
        ["Fight Slavers", "Fight Nobs (elite)", "Flee"],
        [_colosseum_fight, _colosseum_nobs, _colosseum_flee],
    )

    events["CursedTome"] = GameEvent(
        "Cursed Tome",
        ["Read further (take damage)", "Stop reading"],
        [_cursed_tome_take, _cursed_tome_stop],
    )

    events["DrugDealer"] = GameEvent(
        "Drug Dealer",
        ["Obtain J.A.X.", "Transform 2 cards", "Inject Mutagens (gain relic)"],
        [_drug_dealer_jax, _drug_dealer_transform, _drug_dealer_mutagen],
    )

    events["ForgottenAltar"] = GameEvent(
        "Forgotten Altar",
        ["Give Golden Idol (gain Bloody Idol)", "Shed Blood (+5 max hp, lose hp)", "Smash Altar (gain Decay)"],
        [_forgotten_altar_idol, _forgotten_altar_shed, _forgotten_altar_smash],
    )

    events["Ghosts"] = GameEvent(
        "Ghosts",
        ["Become a Ghost (lose max hp, gains Apparitions)", "Leave"],
        [_ghosts_accept, lambda env: None],
    )

    events["KnowingSkull"] = GameEvent(
        "Knowing Skull",
        ["Gold (90g, take 6 dmg)", "Potion (take 6 dmg)", "Card (take 6 dmg)", "Leave (take 6 dmg)"],
        [_skull_gold, _skull_potion, _skull_card, _skull_leave],
    )

    events["MaskedBandits"] = GameEvent(
        "Masked Bandits",
        ["Pay (lose all gold)", "Fight the Bandits"],
        [_masked_bandits_pay, _masked_bandits_fight],
    )

    events["Nest"] = GameEvent(
        "Nest",
        ["Steal (gain gold)", "Join the Cult (take 6 dmg, gain Ritual Dagger)"],
        [_nest_steal, _nest_cult],
    )

    events["TheJoust"] = GameEvent(
        "The Joust",
        ["Bet on Murderer (50g)", "Bet on Owner (50g)"],
        [_joust_bet_murderer, _joust_bet_owner],
    )

    events["TheLibrary"] = GameEvent(
        "The Library",
        ["Read (add a card)", "Sleep (heal)"],
        [_library_read, _library_sleep],
    )

    events["TheMausoleum"] = GameEvent(
        "The Mausoleum",
        ["Open coffin (relic, maybe Writhe)", "Leave"],
        [_mausoleum_open, lambda env: None],
    )

    events["Vampires"] = GameEvent(
        "Vampires",
        ["Become a vampire (lose max hp, gain Bites)", "Become a vampire (lose Blood Vial)", "Leave"],
        [_vampires_accept, _vampires_vial, lambda env: None],
    )

    return events


CITY_EVENTS = _build_city_events()


# =======================================================================
#  Act 3 (Beyond) events — ported from decompiled beyond/*.java
# =======================================================================


# ----- Falling -----

def _falling_remove_skill(env):
    remove_random_card(env, 1)


def _falling_remove_power(env):
    remove_random_card(env, 1)


def _falling_remove_attack(env):
    remove_random_card(env, 1)


# ----- Mind Bloom -----

def _mind_bloom_fight(env):
    # Fight a random Act-1 boss (Guardian/Hexaghost/Slime Boss); rare relic reward
    boss = env.rng.choice(["TheGuardian", "Hexaghost", "SlimeBoss"])
    env._start_battle(boss, boss=True)


def _mind_bloom_upgrade(env):
    # Upgrade all cards, gain Mark of the Bloom (cannot heal)
    for c in env.master_deck:
        if getattr(c, "can_upgrade", lambda: not c.upgraded)():
            c.upgrade()
    gain_relic(env, "MarkOfTheBloom")


def _mind_bloom_gold(env):
    # If floorNum % 50 <= 40: gain 999 gold + 2 Normality; else heal to full + Doubt
    floor = getattr(env, "floor_num", getattr(env, "floor", 0))
    if floor % 50 <= 40:
        gain_gold(env, 999)
        _obtain_card(env, "Normality")
        _obtain_card(env, "Normality")
    else:
        heal_flat(env, env.player.max_hp - env.player.current_hp)
        _obtain_card(env, "Doubt")


# ----- The Moai Head -----

def _moai_head_heal(env):
    # Lose 12.5% (18% at a15) max hp, heal to full
    pct = 0.18 if _asc(env) >= 15 else 0.125
    amt = max(1, round(env.player.max_hp * pct))
    lose_maxhp(env, amt)
    heal_flat(env, env.player.max_hp - env.player.current_hp)


def _moai_head_give_idol(env):
    # Give Golden Idol, gain 333 gold
    env.player.relics = [r for r in env.player.relics
                         if getattr(r, "relic_id", "") != "GoldenIdol"]
    gain_gold(env, 333)


# ----- Mysterious Sphere -----

def _mysterious_sphere_fight(env):
    # Fight 2 Orb Walkers; rare relic + 45-55 gold reward
    env._start_battle("OrbWalker")


def _mysterious_sphere_leave(env):
    pass


# ----- Secret Portal -----

def _secret_portal_take(env):
    # Skip straight to the Act 3 boss (simplified: set a flag; battle handled elsewhere)
    env.phase = env.PHASE_MAP


# ----- Sensory Stone -----

def _sensory_stone_1(env):
    add_random_card(env)


def _sensory_stone_2(env):
    lose_hp_flat(env, 5)
    add_random_card(env)
    add_random_card(env)


def _sensory_stone_3(env):
    lose_hp_flat(env, 10)
    add_random_card(env)
    add_random_card(env)
    add_random_card(env)


# ----- Spire Heart -----

def _spire_heart_continue(env):
    # Progress to the next heart screen (score tracking only in real game)
    pass


# ----- Tomb of Lord Red Mask -----

def _tomb_red_mask_wear(env):
    gain_gold(env, 222)


def _tomb_red_mask_buy(env):
    # Lose all gold, gain Red Mask
    env.gold = 0
    gain_relic(env, "RedMask")


# ----- Winding Halls -----

def _winding_halls_madness(env):
    # Lose 12.5% (18% at a15) hp, gain 2 Madness
    pct = 0.18 if _asc(env) >= 15 else 0.125
    lose_hp_pct(env, pct)
    _obtain_card(env, "Madness")
    _obtain_card(env, "Madness")


def _winding_halls_writhe(env):
    # Heal 25% (20% at a15) hp, gain Writhe
    pct = 0.20 if _asc(env) >= 15 else 0.25
    heal_pct(env, pct)
    _obtain_card(env, "Writhe")


def _winding_halls_maxhp(env):
    # Lose 5% max hp
    amt = max(1, round(env.player.max_hp * 0.05))
    lose_maxhp(env, amt)


def _build_beyond_events() -> Dict[str, GameEvent]:
    events = {}

    events["Falling"] = GameEvent(
        "Falling",
        ["Remove a Skill", "Remove a Power", "Remove an Attack"],
        [_falling_remove_skill, _falling_remove_power, _falling_remove_attack],
    )

    events["MindBloom"] = GameEvent(
        "Mind Bloom",
        ["Fight an Act 1 Boss (rare relic)", "Upgrade all cards (gain Mark of the Bloom)", "Gain 999 gold (2 Normality) / Full heal (Doubt)"],
        [_mind_bloom_fight, _mind_bloom_upgrade, _mind_bloom_gold],
    )

    events["MoaiHead"] = GameEvent(
        "The Moai Head",
        ["Pray to the head (lose max hp, full heal)", "Give Golden Idol (gain 333 gold)", "Leave"],
        [_moai_head_heal, _moai_head_give_idol, lambda env: None],
    )

    events["MysteriousSphere"] = GameEvent(
        "Mysterious Sphere",
        ["Fight 2 Orb Walkers (rare relic)", "Leave"],
        [_mysterious_sphere_fight, _mysterious_sphere_leave],
    )

    events["SecretPortal"] = GameEvent(
        "Secret Portal",
        ["Take the portal (skip to Act 3 boss)", "Leave"],
        [_secret_portal_take, lambda env: None],
    )

    events["SensoryStone"] = GameEvent(
        "Sensory Stone",
        ["Recall Memory 1 (1 card)", "Recall Memory 2 (2 cards, take 5 dmg)", "Recall Memory 3 (3 cards, take 10 dmg)"],
        [_sensory_stone_1, _sensory_stone_2, _sensory_stone_3],
    )

    events["SpireHeart"] = GameEvent(
        "Spire Heart",
        ["Continue"],
        [_spire_heart_continue],
    )

    events["TombRedMask"] = GameEvent(
        "Tomb of Lord Red Mask",
        ["Wear the mask (gain 222 gold)", "Buy the mask (lose all gold, gain Red Mask)", "Leave"],
        [_tomb_red_mask_wear, _tomb_red_mask_buy, lambda env: None],
    )

    events["WindingHalls"] = GameEvent(
        "Winding Halls",
        ["Embrace Madness (lose hp, 2 Madness)", "Ask for relief (heal, gain Writhe)", "Take the path (lose max hp)"],
        [_winding_halls_madness, _winding_halls_writhe, _winding_halls_maxhp],
    )

    return events


BEYOND_EVENTS = _build_beyond_events()


# =======================================================================
#  Shrine events — ported from decompiled shrines/*.java
# =======================================================================


# ----- Accursed Blacksmith -----

def _accursed_blacksmith_forge(env):
    # Upgrade a card of your choice
    upgrade_random_card(env, 1)


def _accursed_blacksmith_rummage(env):
    # Gain Warped Tongs and a Pain curse
    add_curse(env, "Pain")
    gain_relic(env, "WarpedTongs")


# ----- Bonfire Elementals -----

def _bonfire_offer(env):
    # Offer a card: curse -> Spirit Poop; basic -> nothing; common/special -> heal 5;
    # uncommon -> full heal; rare -> full heal + 10 max hp
    rarities = [getattr(c, "rarity", None) for c in env.master_deck]
    # (simplified: random offered card based on deck composition)
    remove_random_card(env, 1)
    # Reward approximated by taking a random card's rarity before removal
    if env.rng.random() < 0.5:
        gain_relic(env, "SpiritPoop")
    else:
        heal_flat(env, 5)


# ----- Designer (Adjustment / Clean Up / Full Service / Punch) -----

def _designer_adjust(env):
    # 40g (50g at a15) -> upgrade 1 (or 2 random) cards
    cost = 50 if _asc(env) >= 15 else 40
    if env.gold < cost:
        return
    lose_gold(env, cost)
    upgrade_random_card(env, 2)


def _designer_cleanup(env):
    # 60g (75g at a15) -> remove 1 (or transform 2) cards
    cost = 75 if _asc(env) >= 15 else 60
    if env.gold < cost:
        return
    lose_gold(env, cost)
    remove_random_card(env, 1)


def _designer_full_service(env):
    # 90g (110g at a15) -> remove 1 + upgrade 1
    cost = 110 if _asc(env) >= 15 else 90
    if env.gold < cost:
        return
    lose_gold(env, cost)
    remove_random_card(env, 1)
    upgrade_random_card(env, 1)


def _designer_punch(env):
    # Lose 3 (5 at a15) hp
    lose_hp_flat(env, 5 if _asc(env) >= 15 else 3)


# ----- Duplicator -----

def _duplicator_copy(env):
    # Duplicate a card of your choice (simplified: add a random card)
    add_random_card(env)


# ----- Face Trader -----

def _face_trader_touch(env):
    # Lose 10% max hp (min 1), gain 75 (50 at a15) gold
    dmg = max(1, int(env.player.max_hp / 10))
    lose_hp_flat(env, dmg)
    gain_gold(env, 50 if _asc(env) >= 15 else 75)


def _face_trader_trade(env):
    # Gain a random face relic (Nloth's Mask / Face of Cleric / etc.)
    face = env.rng.choice([
        "CultistMask", "FaceOfCleric", "GremlinMask", "NlothsMask", "SsserpentHead",
    ])
    gain_relic(env, face)


# ----- Fountain of Cleansing -----

def _fountain_remove_curses(env):
    # Remove all curses (except Ascender's Bane / Curse of the Bell / Necronomicurse)
    env.master_deck[:] = [c for c in env.master_deck
                          if getattr(c, "card_id", "") not in
                          ("AscendersBane", "CurseOfTheBell", "Necronomicurse")
                          or getattr(c, "type", "").value not in ("Curse", "CURSE")]


# ----- Golden Shrine -----

def _gold_shrine_pray(env):
    gain_gold(env, 50 if _asc(env) >= 15 else 100)


def _gold_shrine_desecrate(env):
    gain_gold(env, 275)
    add_curse(env, "Regret")


# ----- Match and Keep! -----

def _gremlin_match_game_play(env):
    # Simplified: match-based card reward (random cards obtained)
    add_random_card(env)


# ----- Wheel of Change (Gremlin Wheel Game) -----

def _gremlin_wheel_spin(env):
    # 6 equal outcomes: gold, relic, full heal, curse, remove card, damage
    result = env.rng.randrange(6)
    if result == 0:
        gain_gold(env, 300)  # Act 3 amount
    elif result == 1:
        gain_random_relic(env)
    elif result == 2:
        heal_flat(env, env.player.max_hp - env.player.current_hp)
    elif result == 3:
        add_curse(env, "Decay")
    elif result == 4:
        remove_random_card(env, 1)
    else:
        pct = 0.15 if _asc(env) >= 15 else 0.10
        lose_hp_pct(env, pct)


# ----- Lab -----

def _lab_potions(env):
    # 2 (3 below a15) random potions
    n = 3 if _asc(env) < 15 else 2
    for _ in range(n):
        add_potion(env)


# ----- N'loth -----

def _nloth_trade_1(env):
    # Trade a random relic for N'loth's Gift
    if env.player.relics:
        env.rng.shuffle(env.player.relics)
        env.player.relics.pop()
    gain_relic(env, "NlothsGift")


def _nloth_trade_2(env):
    if env.player.relics:
        env.rng.shuffle(env.player.relics)
        env.player.relics.pop()
    gain_relic(env, "NlothsGift")


# ----- Note For Yourself -----

def _note_for_yourself_take(env):
    # Obtain stored card, store a card (simplified: add a random card)
    add_random_card(env)


# ----- Purifier (Purification Shrine) -----

def _purification_shrine_purge(env):
    # Remove a card of your choice
    remove_random_card(env, 1)


# ----- Transmorgrifier -----

def _transmogrifier_transform(env):
    # Transform a card of your choice
    transform_random_card(env)


# ----- Upgrade Shrine -----

def _upgrade_shrine_upgrade(env):
    upgrade_random_card(env, 1)


# ----- We Meet Again! -----

def _we_meet_again_potion(env):
    # Lose a random potion (or nothing), gain a random relic
    gain_random_relic(env)


def _we_meet_again_gold(env):
    # Lose some gold, gain a random relic
    amt = env.rng.randint(50, min(150, max(50, env.gold))) if env.gold >= 50 else 0
    if amt:
        lose_gold(env, amt)
    gain_random_relic(env)


def _we_meet_again_card(env):
    # Remove a card, gain a random relic
    remove_random_card(env, 1)
    gain_random_relic(env)


# ----- The Woman in Blue -----

def _woman_in_blue_1(env):
    lose_gold(env, 20)
    add_potion(env)


def _woman_in_blue_2(env):
    lose_gold(env, 30)
    add_potion(env)
    add_potion(env)


def _woman_in_blue_3(env):
    lose_gold(env, 40)
    add_potion(env)
    add_potion(env)
    add_potion(env)


def _woman_in_blue_lemonade(env):
    # Punch: at a15, lose 5% max hp
    if _asc(env) >= 15:
        lose_hp_pct(env, 0.05)


def _build_shrine_events() -> Dict[str, GameEvent]:
    events = {}

    events["AccursedBlacksmith"] = GameEvent(
        "Accursed Blacksmith",
        ["Forge (upgrade a card)", "Rummage (gain Warped Tongs + Pain)", "Leave"],
        [_accursed_blacksmith_forge, _accursed_blacksmith_rummage, lambda env: None],
    )

    events["Bonfire"] = GameEvent(
        "Bonfire Elementals",
        ["Offer a card"],
        [_bonfire_offer],
    )

    events["Designer"] = GameEvent(
        "Designer",
        ["Adjust (upgrade cards)", "Clean Up (remove cards)", "Full Service (remove + upgrade)", "Punch (lose hp)"],
        [_designer_adjust, _designer_cleanup, _designer_full_service, _designer_punch],
    )

    events["Duplicator"] = GameEvent(
        "Duplicator",
        ["Duplicate a card", "Leave"],
        [_duplicator_copy, lambda env: None],
    )

    events["FaceTrader"] = GameEvent(
        "Face Trader",
        ["Touch the face (dmg + gold)", "Trade a face (gain face relic)", "Leave"],
        [_face_trader_touch, _face_trader_trade, lambda env: None],
    )

    events["FountainOfCurseRemoval"] = GameEvent(
        "Fountain of Cleansing",
        ["Remove all curses", "Leave"],
        [_fountain_remove_curses, lambda env: None],
    )

    events["GoldShrine"] = GameEvent(
        "Golden Shrine",
        ["Pray (gain gold)", "Desecrate (gain 275 gold + Regret)", "Leave"],
        [_gold_shrine_pray, _gold_shrine_desecrate, lambda env: None],
    )

    events["GremlinMatchGame"] = GameEvent(
        "Match and Keep!",
        ["Play (obtain cards)"],
        [_gremlin_match_game_play],
    )

    events["GremlinWheelGame"] = GameEvent(
        "Wheel of Change",
        ["Spin the wheel"],
        [_gremlin_wheel_spin],
    )

    events["Lab"] = GameEvent(
        "Lab",
        ["Obtain potions"],
        [_lab_potions],
    )

    events["Nloth"] = GameEvent(
        "N'loth",
        ["Trade a relic for N'loth's Gift", "Trade a relic for N'loth's Gift", "Leave"],
        [_nloth_trade_1, _nloth_trade_2, lambda env: None],
    )

    events["NoteForYourself"] = GameEvent(
        "Note For Yourself",
        ["Take the stored card", "Leave"],
        [_note_for_yourself_take, lambda env: None],
    )

    events["PurificationShrine"] = GameEvent(
        "Purifier",
        ["Purge a card", "Leave"],
        [_purification_shrine_purge, lambda env: None],
    )

    events["Transmogrifier"] = GameEvent(
        "Transmorgrifier",
        ["Transform a card", "Leave"],
        [_transmogrifier_transform, lambda env: None],
    )

    events["UpgradeShrine"] = GameEvent(
        "Upgrade Shrine",
        ["Upgrade a card", "Leave"],
        [_upgrade_shrine_upgrade, lambda env: None],
    )

    events["WeMeetAgain"] = GameEvent(
        "We Meet Again!",
        ["Give a potion (gain relic)", "Pay gold (gain relic)", "Give a card (gain relic)", "Leave"],
        [_we_meet_again_potion, _we_meet_again_gold, _we_meet_again_card, lambda env: None],
    )

    events["WomanInBlue"] = GameEvent(
        "The Woman in Blue",
        ["Buy 1 potion (20g)", "Buy 2 potions (30g)", "Buy 3 potions (40g)", "Leave (lemonade)"],
        [_woman_in_blue_1, _woman_in_blue_2, _woman_in_blue_3, _woman_in_blue_lemonade],
    )

    return events


SHRINE_EVENTS = _build_shrine_events()
