"""Card fidelity audit: compare decompiled Java card ground truth against the
Rust engine implementation (card.rs cost table + game.rs play effects).

Outputs a discrepancy report. Ground truth = decompiled base game (A0 values).
"""
import os
import re
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECOMP = os.path.join(ROOT, "decompiled", "com", "megacrit", "cardcrawl", "cards")
CARD_RS = os.path.join(ROOT, "slay_next", "rust_engine", "src", "card.rs")
GAME_RS = os.path.join(ROOT, "slay_next", "rust_engine", "src", "game.rs")

NAME_ALIAS = {
    "StrikeRed": "Strike_R", "DefendRed": "Defend_R",
    "StrikeGreen": "Strike_G", "DefendGreen": "Defend_G",
    "StrikeBlue": "Strike_B", "DefendBlue": "Defend_B",
    "StrikePurple": "Strike_P", "DefendPurple": "Defend_P",
    "ShrugItOff": "ShrugItOff", "BattleTrance": "BattleTrance",
}


def parse_java_cards():
    """Extract real base values from decompiled card classes."""
    truth = {}
    for path in glob.glob(os.path.join(DECOMP, "**", "*.java"), recursive=True):
        cls = os.path.splitext(os.path.basename(path))[0]
        src = open(path, encoding="utf-8", errors="ignore").read()
        if "extends AbstractCard" not in src and "AbstractCard" not in src:
            continue
        entry = {}
        m = re.search(r"this\.cost\s*=\s*(\d+)", src)
        if not m:
            # most cards pass cost as the 4th super() arg: super(ID, NAME, IMG, COST, DESC...)
            m = re.search(r"super\(ID,.*?\",\s*(-?\d+),", src)
        if m:
            entry["cost"] = int(m.group(1))
        m = re.search(r"this\.baseDamage\s*=\s*(\d+)", src)
        if m:
            entry["damage"] = int(m.group(1))
        m = re.search(r"this\.baseBlock\s*=\s*(\d+)", src)
        if m:
            entry["block"] = int(m.group(1))
        m = re.search(r"this\.magicNumber\s*=\s*(\d+)", src)
        if m:
            entry["magic"] = int(m.group(1))
        m = re.search(r"this\.timesUpgraded|upgradeDamage\((\d+)\)", src)
        up = re.search(r"upgradeDamage\((\d+)\)", src)
        if up:
            entry["damage_up"] = entry.get("damage", 0) + int(up.group(1))
        ub = re.search(r"upgradeBlock\((\d+)\)", src)
        if ub:
            entry["block_up"] = entry.get("block", 0) + int(ub.group(1))
        uc = re.search(r"upgradeBaseCost\((\d+)\)", src)
        if uc:
            entry["cost_up"] = int(uc.group(1))
        if entry:
            truth[cls] = entry
    return truth


def parse_rust_costs():
    """Invert the card.rs cost() match table into {CardId: cost}."""
    src = open(CARD_RS, encoding="utf-8", errors="ignore").read()
    i = src.find("pub fn cost(")
    j = src.find("pub fn is_target_required", i)
    body = src[i:j] if i >= 0 else ""
    body = body.replace("\n", " ")
    costs = {}
    # flat arms: CardId::A | CardId::B ... => N,
    for m in re.finditer(r"((?:CardId::\w+\s*\|?\s*)+)=>\s*(-?\d+)\s*,", body):
        for cid in re.findall(r"CardId::(\w+)", m.group(1)):
            costs[cid] = int(m.group(2))
    # variable upgrade-cost arms: CardId::X => if upgraded { U } else { B },
    for m in re.finditer(r"CardId::(\w+)\s*=>\s*if upgraded \{ (\d+) \} else \{ (\d+) \}", body):
        costs[m.group(1)] = int(m.group(3))  # base (non-upgraded) cost
    # everything else defaults to 1
    for m in re.finditer(r"CardId::(\w+),", src[src.find("pub enum CardId"):src.find("pub fn from_str")]):
        costs.setdefault(m.group(1), 1)
    return costs


def parse_rust_effects():
    """Approximate extraction of base/upgraded damage/block values from game.rs
    card play arms. Returns {CardId: {damage, damage_up, block, block_up}}."""
    src = open(GAME_RS, encoding="utf-8", errors="ignore").read()
    effects = {}
    arms = re.split(r"\n\s*CardId::", src)
    for arm in arms[1:]:
        head = re.match(r"([\w\s|]+?)\s*=>", arm)
        if not head:
            continue
        ids = re.findall(r"(\w+)", head.group(1))
        block_txt = arm[:arm.find("CardId::") if "CardId::" in arm else len(arm)]
        info = {}
        m = re.search(r"calc_dmg\(if upgraded\s*\{\s*(\d+)\s*\}\s*else\s*\{\s*(\d+)\s*\}", block_txt)
        if m:
            info["damage_up"] = int(m.group(1))
            info["damage"] = int(m.group(2))
        else:
            m = re.search(r"calc_dmg\((\d+)\s*,", block_txt)
            if m:
                info["damage"] = int(m.group(1))
        m = re.search(r"add_block\(if upgraded\s*\{\s*(\d+)\s*\}\s*else\s*\{\s*(\d+)\s*\}", block_txt)
        if m:
            info["block_up"] = int(m.group(1))
            info["block"] = int(m.group(2))
        else:
            m = re.search(r"add_block\((\d+)\)", block_txt)
            if m:
                info["block"] = int(m.group(1))
        if info:
            for cid in ids:
                effects.setdefault(cid, {}).update(info)
    return effects


def main():
    truth = parse_java_cards()
    rust_costs = parse_rust_costs()
    rust_fx = parse_rust_effects()

    # Map java class names -> rust ids
    def rust_id(cls):
        if cls in NAME_ALIAS:
            return NAME_ALIAS[cls]
        return cls

    problems = []
    checked = 0
    for cls, t in sorted(truth.items()):
        rid = rust_id(cls)
        # cost check
        if "cost" in t and rid in rust_costs:
            checked += 1
            if rust_costs[rid] != t["cost"]:
                problems.append(f"COST  {cls:<22} real={t['cost']} rust={rust_costs[rid]}")
        fx = rust_fx.get(rid, {})
        if "damage" in t and "damage" in fx and fx["damage"] != t["damage"]:
            problems.append(f"DAMAGE {cls:<21} real={t['damage']} rust={fx['damage']}")
        if "block" in t and "block" in fx and fx["block"] != t["block"]:
            problems.append(f"BLOCK  {cls:<22} real={t['block']} rust={fx['block']}")
        if "damage_up" in t and "damage_up" in fx and fx["damage_up"] != t["damage_up"]:
            problems.append(f"DMG+  {cls:<22} real={t['damage_up']} rust={fx['damage_up']}")
        if "block_up" in t and "block_up" in fx and fx["block_up"] != t["block_up"]:
            problems.append(f"BLK+  {cls:<22} real={t['block_up']} rust={fx['block_up']}")

    print(f"[AUDIT] Java card classes parsed: {len(truth)} | cost-checked vs card.rs: {checked}")
    print(f"[AUDIT] game.rs effect arms parsed: {len(rust_fx)}")
    print(f"[AUDIT] Discrepancies found: {len(problems)}")
    for p in problems:
        print("  " + p)


if __name__ == "__main__":
    main()
