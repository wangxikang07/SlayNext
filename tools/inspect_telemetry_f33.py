import glob
import json
import os

INST = r"C:\made_in_AI\slay\_sts_instances"
telemetry_files = glob.glob(os.path.join(INST, "p*", "telemetry.jsonl"))

collector_entries = []
champ_entries = []

for tf in telemetry_files:
    if not os.path.exists(tf):
        continue
    with open(tf, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            monsters = str(row.get("monsters", ""))
            floor = row.get("floor", 0)
            if floor == 33 or "Collector" in monsters:
                collector_entries.append(row)
            elif "Champ" in monsters:
                champ_entries.append(row)

print(f"Found {len(collector_entries)} telemetry lines for Collector / Floor 33")
print(f"Found {len(champ_entries)} telemetry lines for Champ")

if collector_entries:
    # Print sample of turns around turn 4 ("You are Mine!") and potion usage
    for e in collector_entries[:15]:
        print(f"Floor {e.get('floor')}, Turn {e.get('turn')}: Player HP={e.get('player_hp')}/{e.get('player_max_hp')} Block={e.get('player_block')} Vuln={e.get('player_vuln', e.get('vuln'))} Weak={e.get('player_weak', e.get('weak'))} Action={e.get('action_name', e.get('action'))} ActionType={e.get('action_type')}")
