import glob
import os
import json

runs = sorted(glob.glob("_sts_instances/p*/runs/IRONCLAD/*.run"), key=os.path.getmtime)[-17:]
for i, r in enumerate(runs, 1):
    with open(r, "r", encoding="utf-8", errors="ignore") as f:
        d = json.load(f)
    fl = d.get("floor_reached")
    vic = d.get("victory")
    killer = d.get("killed_by")
    damages = d.get("damage_taken", [])
    boss_dmg = [entry for entry in damages if entry.get("floor") in (16, 33, 50, 51)]
    hp_hist = d.get("current_hp_per_floor", [])
    max_hp_hist = d.get("max_hp_per_floor", [])
    
    # Entering Floor 16 is end of floor 15 (index 14)
    hp_enter_boss1 = f"{hp_hist[14]}/{max_hp_hist[14]}" if len(hp_hist) > 14 else "N/A"
    # Entering Floor 33 is end of floor 32 (index 31)
    hp_enter_boss2 = f"{hp_hist[31]}/{max_hp_hist[31]}" if len(hp_hist) > 31 else "N/A"
    # Entering Floor 50 is end of floor 49 (index 48)
    hp_enter_boss3 = f"{hp_hist[48]}/{max_hp_hist[48]}" if len(hp_hist) > 48 else "N/A"
    
    deck = d.get("master_deck", [])
    powers = [c for c in deck if any(p in c for p in ["Barricade", "Demon", "Corruption", "FeelNoPain", "DarkEmbrace", "Inflame", "Metallicize", "Rupture", "Combust"])]
    scaling = [c for c in deck if any(p in c for p in ["SpotWeakness", "LimitBreak", "DemonForm", "Inflame"])]
    defense = [c for c in deck if any(p in c for p in ["Impervious", "FlameBarrier", "PowerThrough", "SecondWind", "Entrench", "GhostlyArmor", "ShrugItOff", "Disarm"])]
    
    print(f"Run #{i:2d} | Floor {fl:2d} | {'VICTORY' if vic else f'Defeat by {killer}':<24}")
    print(f"   Entering HP -> Act1 Boss: {hp_enter_boss1} | Act2 Boss: {hp_enter_boss2} | Act3 Boss: {hp_enter_boss3}")
    print(f"   Deck ({len(deck)}): Powers={len(powers)} ({powers}), Scaling={len(scaling)} ({scaling}), KeyDefense={len(defense)} ({defense})")
    for b in boss_dmg:
        print(f"   * Boss F{b.get('floor')} vs {b.get('enemies')}: DmgTaken={b.get('damage')}, Turns={b.get('turns')}")
    print()
