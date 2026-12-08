"""Act 2/3 monster sequence mining — Guardian-method applied downstream.

Scans every obsdump*.jsonl (current + archived), reconstructs battles per
instance, and for floors >= 17 (Act 2/3) extracts per-monster INTENT
TRANSITION sequences (a monster turn = a maximal run of identical intent
across player decisions; powers/HP changes also delimit turns).

Output per monster: first-turn distribution, transition chains, and full
battle sequences — the indictment corpus to check monster.rs against.
"""
import collections
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INST = os.path.join(ROOT, "_sts_instances")

ACT2_MONSTERS = {
    "Byrd", "Chosen", "Shelled Parasite", "Spheric Guardian", "Snake Plant",
    "Snecko", "Centurion", "Healer", "Mystic", "Book of Stabbing",
    "Gremlin Leader", "Taskmaster", "Champ", "Bronze Automaton",
    "The Collector", "Torch Head",
    "Darkling", "Orb Walker", "Spiker", "Exploder", "Repulsor", "Maw",
    "Transient", "Nemesis", "Giant Head", "Reptomancer", "Dagger",
    "Time Eater", "Awakened One", "Donu", "Deca", "Sentry (Act 2)",
}


def load_battles(min_floor=17):
    battles = []
    for path in sorted(glob.glob(os.path.join(INST, "p*", "obsdump*.jsonl"))):
        recs = []
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                try:
                    recs.append(json.loads(line))
                except Exception:
                    continue
        recs.sort(key=lambda r: r["t"])
        cur = []
        for r in recs:
            if cur and (r["t"] - cur[-1]["t"] > 8000 or r["floor"] != cur[-1]["floor"]):
                battles.append(cur)
                cur = []
            cur.append(r)
        if cur:
            battles.append(cur)
    deep = [b for b in battles if max(r["floor"] for r in b) >= min_floor]
    return deep


def monster_state(r, name):
    for m in r["snap"]["monsters"]:
        if m["name"] == name:
            return (m.get("intent", "?"), m.get("hp"), str(m.get("powers", {})))
    return None


def mine():
    battles = load_battles()
    print(f"[MINE] deep battles (floor>=17): {len(battles)}", flush=True)
    seqs = collections.defaultdict(list)      # name -> list of intent sequences
    chains = collections.defaultdict(collections.Counter)
    first_turn = collections.defaultdict(collections.Counter)
    samples = collections.defaultdict(list)

    for b in battles:
        names = []
        for r in b:
            for m in r["snap"]["monsters"]:
                if m["name"] not in names:
                    names.append(m["name"])
        for name in names:
            seq = []
            last = None
            for r in b:
                st = monster_state(r, name)
                if st is None:
                    continue
                if last is None or st[0] != last[0] or st[2] != last[2]:
                    # New monster turn: intent changed, or powers changed
                    # (same intent with new stacks = a new move landed).
                    seq.append(st[0])
                    last = st
            if len(seq) >= 2:
                seqs[name].append(seq)
                first_turn[name][seq[0]] += 1
                for a, b2 in zip(seq, seq[1:]):
                    chains[name][(a, b2)] += 1
                if len(samples[name]) < 3:
                    samples[name].append(" -> ".join(seq))

    print(f"[MINE] monsters with sequences: {len(seqs)}", flush=True)
    focus = sorted(seqs.keys(), key=lambda k: -len(seqs[k]))
    for name in focus:
        n = len(seqs[name])
        print(f"\n===== {name} (battles={n}) =====", flush=True)
        print(f"  first-turn: {dict(first_turn[name].most_common(6))}", flush=True)
        print(f"  chains: {chains[name].most_common(8)}", flush=True)
        for s in samples[name]:
            print(f"  seq: {s}", flush=True)


if __name__ == "__main__":
    mine()
