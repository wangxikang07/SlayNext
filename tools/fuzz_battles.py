"""Fuzz full battles (including boss splits/summons) to find when MCTS's
flat action encoding overflows ACTION_SPACE=66."""
import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sts_env.game_context import GameContext
from training.mcts import valid_flat, apply_flat_action, ACTION_SPACE
from sts_env.cards.ironclad import create_card

DECK = ["Strike_R"]*5 + ["Defend_R"]*4 + ["Bash"] + \
       ["Havoc", "InfernalBlade", "PowerThrough", "DualWield", "Exhume",
        "BattleTrance", "Offering", "PommelStrike", "ShrugItOff", "Warcry",
        "Anger", "Cleave", "SwordBoomerang", "TwinStrike", "Headbutt",
        "FiendFire", "RecklessCharge", "WildStrike", "Bloodletting",
        "BurningPact", "TrueGrit", "DoubleTap", "Rage", "Flex"]

MONSTERS = ["SlimeBoss", "GremlinLeader", "Reptomancer", "TheCollector",
            "AwakenedOne", "GremlinNob", "Lagavulin", "BookOfStabbing",
            "GiantHead", "SnakePlant", "Nemesis", "TimeEater", "Champ",
            "BronzeAutomaton", "Hexaghost", "TheGuardian", "Donu", "Deca"]


def run_one(seed):
    random.seed(seed)
    mid = random.choice(MONSTERS)
    game = GameContext(DECK, [mid])
    # give potions to exercise potion actions
    from sts_env.potions import all_potion_ids
    for i in range(3):
        game.player.potions[i] = random.choice(all_potion_ids())

    steps = 0
    while not game.is_terminal() and steps < 300:
        steps += 1
        if game.phase != "PLAYER":
            game.run_monster_turn()
            continue
        vf = valid_flat(game)
        if not vf:
            game.end_player_turn()
            continue
        for a in vf:
            if a < 0 or a >= ACTION_SPACE:
                return (mid, a, len(game.player.hand),
                        len(game.alive_monsters()),
                        len(game.player.potions))
        a = random.choice(vf)
        apply_flat_action(game, a)
    return None


def main():
    bad = None
    for seed in range(2000):
        r = run_one(seed)
        if r:
            bad = (seed,) + r
            break
    if bad:
        seed, mid, a, hand, alive, potions = bad
        print(f"OVERFLOW seed={seed} monster={mid} action={a} "
              f"hand={hand} alive={alive} potions={potions}")
    else:
        print("2000 局战斗无溢出")


if __name__ == "__main__":
    main()
