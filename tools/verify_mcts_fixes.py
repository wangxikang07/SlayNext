import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from slay_next.engine_version import guard
guard()
import sts_rust_engine as E

print("=== VERIFYING MCTS FIXES ===")

# Test 1: Full HP player with Blood Potion, Fire Potion, Block Potion against Cultist
# When energy is 0, valid actions should NOT include Blood Potion, and MCTS should pick End Turn (65)
player = (80, 80, 0, 0, 3, [])
potions = ['BloodPotion', 'FirePotion', 'BlockPotion']
relics = ['Burning Blood']
hand = [('Strike_R', None), ('Defend_R', None)]
draw = [('Strike_R', None), ('Defend_R', None)] * 5
discard = []
exhaust = []
monsters = [('Cultist', 50, 50, 0, True, 'BUFF', 0, 0, 0, 0)]
monster_powers = [[]]
turn = 1
rng_seed = 42

ACTION_END_TURN = 75
POTION_RANGE = range(50, 75)

act, pol = E.sync_battle_mcts(player, potions, relics, hand, draw, discard, exhaust, monsters, monster_powers, turn, rng_seed, n_sims=100)
print(f"Test 1 (0 energy, 80/80 HP against Cultist): chosen action = {act}")
print(f"  Blood Potion prob: {sum(pol[50:55]):.4f}")
print(f"  Fire Potion prob: {sum(pol[55:60]):.4f}")
print(f"  Block Potion prob: {sum(pol[60:65]):.4f}")
print(f"  End Turn ({ACTION_END_TURN}) prob: {pol[ACTION_END_TURN]:.4f}")
assert act == ACTION_END_TURN, f"Expected End Turn ({ACTION_END_TURN}) when 0 energy, but got {act}!"
assert sum(pol[50:55]) == 0.0, f"Blood Potion at full HP must have 0 probability, got {sum(pol[50:55])}!"
print(">>> TEST 1 PASSED: Zero potions wasted when energy is 0!")

# Test 2: Turn 1 against Cultist with 3 energy, holding Demon Form, Strike, Defend
player = (80, 80, 0, 3, 3, [])
hand = [('Demon Form', None), ('Strike_R', None), ('Defend_R', None)]
act, pol = E.sync_battle_mcts(player, potions, relics, hand, draw, discard, exhaust, monsters, monster_powers, turn, rng_seed, n_sims=100)
print(f"\nTest 2 (Turn 1 against Cultist, Demon Form + Strike + Defend): chosen action = {act}")
print(f"  Demon Form (40) prob: {pol[40]:.4f}")
print(f"  Strike (4) prob: {pol[4]:.4f}")
print(f"  Defend (42) prob: {pol[42]:.4f}")
print(f"  Potions prob: {sum(pol[50:75]):.4f}")
assert act not in POTION_RANGE, f"Potions must not be chosen against Cultist, got potion action {act}!"
assert act == 40, f"Expected Demon Form (40) to be chosen, but got {act}!"
print(">>> TEST 2 PASSED: Demon Form chosen over Strike, zero potions burned!")

# Test 3: Turn 1 against Bronze Automaton (300 HP)
monsters = [('BronzeAutomaton', 300, 300, 0, True, 'BUFF', 0, 0, 9, 0)]
act, pol = E.sync_battle_mcts(player, potions, relics, hand, draw, discard, exhaust, monsters, monster_powers, turn, rng_seed, n_sims=100)
print(f"\nTest 3 (Turn 1 against Bronze Automaton): chosen action = {act}")
print(f"  Demon Form (40) prob: {pol[40]:.4f}")
print(f"  Strike (4) prob: {pol[4]:.4f}")
assert act == 40, f"Expected Demon Form (40) against Automaton, but got {act}!"
print(">>> TEST 3 PASSED: Demon Form chosen against Bronze Automaton!")

print("\nALL VERIFICATION TESTS PASSED SUCCESSFULLY!")
