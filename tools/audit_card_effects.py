"""Card special-effect fidelity audit: compare semantic effects (draw count,
energy gain, magic number, exhaust) between decompiled Java cards and the
Rust engine (game.rs play arms + card.rs exhaust list)."""
import os
import re
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARDS = os.path.join(ROOT, "decompiled", "com", "megacrit", "cardcrawl", "cards")
GAME_RS = os.path.join(ROOT, "slay_next", "rust_engine", "src", "game.rs")
CARD_RS = os.path.join(ROOT, "slay_next", "rust_engine", "src", "card.rs")

ALIAS = {
    "StrikeRed": "Strike_R", "DefendRed": "Defend_R",
    "StrikeGreen": "Strike_G", "DefendGreen": "Defend_G",
    "StrikeBlue": "Strike_B", "DefendBlue": "Defend_B",
    "StrikePurple": "Strike_P", "DefendPurple": "Defend_P",
}


def parse_java():
    truth = {}
    for path in glob.glob(os.path.join(CARDS, "**", "*.java"), recursive=True):
        cls = os.path.splitext(os.path.basename(path))[0]
        src = open(path, encoding="utf-8", errors="ignore").read()
        if "extends AbstractCard" not in src:
            continue
        e = {}
        m = re.search(r"this\.magicNumber\s*=\s*(\d+)", src)
        if m:
            e["magic"] = int(m.group(1))
        draws = re.findall(r"DrawCardAction\([^,)]*,\s*(\d+)\)", src)
        draws += re.findall(r"this\.draw\((\d+)\)", src)
        draws += re.findall(r"drawCards?\((\d+)\)", src)
        if draws:
            e["draw"] = max(int(d) for d in draws)
        en = re.findall(r"gainEnergy\((\d+)\)", src) + re.findall(r"GainEnergyAction\((\d+)\)", src)
        en += re.findall(r"GainEnergyAction\([^,)]*,\s*(\d+)\)", src)
        if en:
            e["energy"] = max(int(x) for x in en)
        if re.search(r"this\.exhaust\s*=\s*true", src):
            e["exhaust"] = True
        if re.search(r"this\.ethereal\s*=\s*true", src):
            e["ethereal"] = True
        if e:
            truth[cls] = e
    return truth


def parse_rust_arms():
    src = open(GAME_RS, encoding="utf-8", errors="ignore").read()
    fx = {}
    arms = re.split(r"\n\s*CardId::", src)
    for arm in arms[1:]:
        head = re.match(r"([\w\s|]+?)\s*=>", arm)
        if not head:
            continue
        ids = [w for w in re.findall(r"(\w+)", head.group(1)) if w != "CardId"]
        body = arm
        info = {}
        d = re.findall(r"draw_cards\((\w+|\d+)", body)
        d = [x for x in d if x.isdigit()]
        if d:
            info["draw"] = max(int(x) for x in d)
        en = re.findall(r"energy\s*\+=\s*(\d+)", body)
        if en:
            info["energy"] = max(int(x) for x in en)
        for cid in ids:
            fx.setdefault(cid, {}).update(info)
    return fx


def parse_rust_exhausts():
    src = open(CARD_RS, encoding="utf-8", errors="ignore").read()
    i = src.find("pub fn exhausts(")
    j = src.find("pub fn", i + 10)
    body = src[i:j] if i >= 0 else ""
    return set(re.findall(r"CardId::(\w+)", body))


def main():
    truth = parse_java()
    rust_fx = parse_rust_arms()
    rust_ex = parse_rust_exhausts()
    problems = []
    checked = 0
    for cls, t in sorted(truth.items()):
        rid = ALIAS.get(cls, cls)
        rf = rust_fx.get(rid, {})
        checked += 1
        if "draw" in t:
            if rf.get("draw") != t["draw"]:
                problems.append(f"DRAW   {cls:<22} real={t['draw']} rust={rf.get('draw')}")
        if "energy" in t:
            if rf.get("energy") != t["energy"]:
                problems.append(f"ENERGY {cls:<22} real={t['energy']} rust={rf.get('energy')}")
        if t.get("exhaust") and rid not in rust_ex:
            problems.append(f"EXH    {cls:<22} real=exhausts rust=not in exhausts()")
    print(f"[AUDIT] Java cards parsed: {len(truth)} | rust arms: {len(rust_fx)} | exhaust list: {len(rust_ex)}")
    print(f"[AUDIT] Discrepancies: {len(problems)}")
    for p in problems:
        print("  " + p)


if __name__ == "__main__":
    main()
