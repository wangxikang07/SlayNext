"""Event fidelity digest: extract key numeric effects from decompiled event
classes and print them side-by-side for manual comparison with events.rs."""
import os
import re
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVDIR = os.path.join(ROOT, "decompiled", "com", "megacrit", "cardcrawl", "events")

TARGETS = [
    # sim name -> real class names where different
    "AccursedBlacksmith", "Bonfire", "Colosseum", "BackToBasics",
    "MindBloom", "GremlinWheelGame", "DeadAdventurer", "WomanInBlue",
    "Lab", "WindingHalls", "ShiningLight", "Cleric", "FaceTrader",
    "GoldenIdolEvent", "GremlinMatchGame", "TheJoust", "MaskedBandits",
    "ForgottenAltar", "CursedTome", "KnowingSkull", "Sssserpent",
    "Ghosts", "Addict", "TheLibrary", "TheMausoleum", "Nest", "Vampires",
    "LivingWall", "BigFish", "Mushrooms", "GoldenWing", "ScrapOoze",
    "GoopPuddle", "Falling", "MoaiHead", "MysteriousSphere",
]

PATTERNS = [
    r"loseHp\(([^)]*)\)",
    r"heal\(([^)]*)\)",
    r"increaseMaxHp\(([^)]*)\)",
    r"gainGold\(([^)]*)\)",
    r"loseGold\(([^)]*)\)",
    r"gainEnergy\(([^)]*)\)",
    r"new GainBlockAction[^,]*,\s*(\d+)",
    r"= (\d+);",
]


def main():
    files = glob.glob(os.path.join(EVDIR, "**", "*.java"), recursive=True)
    by_name = {os.path.splitext(os.path.basename(f))[0]: f for f in files}
    for t in TARGETS:
        path = by_name.get(t)
        if not path:
            print(f"\n=== {t}: FILE NOT FOUND ===")
            continue
        src = open(path, encoding="utf-8", errors="ignore").read()
        print(f"\n=== {t} ===")
        # numeric constants & field assignments
        for m in re.finditer(r"(?:private|public|protected)?\s*(?:static\s+)?(?:final\s+)?(?:int|float)\s+(\w+)\s*=\s*([^;]+);", src):
            name, val = m.group(1), m.group(2).strip()
            if re.search(r"\d", val) and not name[0].isupper() is False:
                if any(k in name.lower() for k in ("dmg", "hp", "gold", "heal", "loss", "amt", "amount", "chance", "cost", "num")):
                    print(f"  const {name} = {val[:60]}")
        # key action calls
        for pat in PATTERNS[:6]:
            for m in re.finditer(pat, src):
                arg = m.group(1)[:50]
                if re.search(r"\d", arg):
                    print(f"  call {pat.split('(')[0]}({arg})")
        # relic/card rewards
        for m in re.finditer(r"obtainRelic\(\"?(\w+)", src):
            print(f"  relic {m.group(1)}")
        for m in re.finditer(r"OPTIONS\[(\d+)\]", src):
            pass


if __name__ == "__main__":
    main()
