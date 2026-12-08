import glob
import json
import os

INST = r"C:\made_in_AI\slay\_sts_instances"
telemetry_files = glob.glob(os.path.join(INST, "p*", "telemetry.jsonl"))

# Look at entries from the most recent runs (last 2000 lines of each file)
recent_collector_turns = []
for tf in telemetry_files:
    if not os.path.exists(tf):
        continue
    with open(tf, encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
        for line in lines[-2000:]:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("floor") == 33:
                recent_collector_turns.append(row)

print(f"Found {len(recent_collector_turns)} recent floor 33 telemetry records.")
# Group by time/battle
battles = {}
for r in recent_collector_turns:
    # cluster within 10 minutes
    t = r.get("t", 0)
    # find cluster
    matched = None
    for k in battles:
        if abs(k - t) < 600000:
            matched = k
            break
    if matched is None:
        battles[t] = [r]
    else:
        battles[matched].append(r)

print(f"Identified {len(battles)} battles at floor 33.")
for bt, rows in list(battles.items())[-5:]:
    rows.sort(key=lambda x: x.get("turn", 0))
    monsters_names = [m.get("name") for m in rows[0].get("monsters", [])]
    print(f"\nBattle at timestamp {bt} (Monsters: {monsters_names}):")
    for r in rows:
        p = r.get("player", {})
        pred = r.get("predicted", {})
        act = r.get("actual", {})
        mons = [(m.get("name"), m.get("intent"), m.get("dmg"), m.get("hits")) for m in r.get("monsters", [])]
        print(f"  Turn {r.get('turn')}: Player HP={p.get('hp')} Block={p.get('block')} | Pred Inc={pred.get('incoming')} Unblk={pred.get('unblocked')} | Act Lost={act.get('hp_lost')} | Monsters={mons}")
