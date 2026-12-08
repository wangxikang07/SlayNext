"""Fuzz every card in random game states to find crashes (target=None, empty
hand, empty draw pile, dead monsters, etc.) before long training runs."""
import sys, os, random, traceback
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sts_env.cards.ironclad import IRONCLAD_CARDS, create_card
from sts_env.game_context import GameContext
from sts_env.card import CardTarget
from sts_env.monsters import create_any_monster


def fuzz_card(cid, cls, trials=200):
    crashes = []
    for t in range(trials):
        # random monster (may have minions / split / spawn)
        mid = random.choice(["Cultist", "JawWorm", "LouseNormal", "GremlinNob",
                             "SlimeBoss", "GremlinLeader", "Reptomancer",
                             "TheCollector", "AwakenedOne"])
        try:
            game = GameContext([], [mid])
        except Exception:
            continue
        p = game.player
        # random player state
        p.current_hp = random.randint(1, 80)
        p.energy = random.randint(0, 5)
        # sometimes give random powers
        if random.random() < 0.3:
            from sts_env.powers import StrengthPower, VulnerablePower, WeakPower
            p.add_power(StrengthPower(p, random.randint(-3, 5)))
        # random hand with extra cards
        try:
            card = cls()
        except Exception as e:
            crashes.append((t, "construct", repr(e)))
            continue
        p.hand = [card]
        for _ in range(random.randint(0, 10)):
            extra = create_card(random.choice(list(IRONCLAD_CARDS.keys())))
            p.hand.append(extra)
        # random draw pile / discard
        for _ in range(random.randint(0, 5)):
            p.draw_pile.append(create_card(random.choice(list(IRONCLAD_CARDS.keys()))))
        # sometimes kill all monsters (target=None path)
        if random.random() < 0.3:
            for m in game.monsters:
                m.current_hp = 0
                m.is_dead = True
                m.is_dying = True
        # pick a target like play_card would
        target = None
        if card.target in (CardTarget.ENEMY, CardTarget.SELF_AND_ENEMY):
            alive = game.alive_monsters()
            target = random.choice(alive) if alive else None
        try:
            # replicate play_card's pre-computation
            if card.base_damage >= 0:
                card.damage = card.calculate_card_damage(p, target) if target else card._calc_damage(p)
            if card.base_block >= 0:
                card.apply_powers_to_block(p)
            if card.base_magic_number >= 0:
                card.magic_number = card.base_magic_number
            card.use(p, target)
        except Exception as e:
            crashes.append((t, type(e).__name__, str(e)))
            if len(crashes) >= 3:
                break
    return crashes


def main():
    random.seed(0)
    total_bad = 0
    for cid, cls in sorted(IRONCLAD_CARDS.items()):
        crashes = fuzz_card(cid, cls)
        if crashes:
            total_bad += len(crashes)
            print(f"CRASH {cid}:")
            for c in crashes[:3]:
                print(f"    {c}")
    print(f"\n总计 {total_bad} 种崩溃场景")


if __name__ == "__main__":
    main()
