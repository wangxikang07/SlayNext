"""Telemetry work-order viewer: list the prediction-vs-actual divergences.

Every |delta| > 0 record is a simulator work order (charter §6); |delta| >= 3
is a priority ticket. Prints each ticket with the monster lineup and intents
that produced it.
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INST = os.path.join(ROOT, "_sts_instances")

recs = []
for f in glob.glob(os.path.join(INST, "p*", "telemetry.jsonl")):
    with open(f, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                recs.append(json.loads(line))
            except Exception:
                continue

print(f"[TEL] records: {len(recs)}")
deltas = [abs(x["delta"]["hp"]) for x in recs]
zero = sum(1 for d in deltas if d == 0)
big = [x for x in recs if abs(x["delta"]["hp"]) >= 3]
print(f"[TEL] exact match: {zero}/{len(recs)} | priority tickets (|delta|>=3): {len(big)}")

for x in sorted(big, key=lambda r: -abs(r["delta"]["hp"])):
    mons = [(m["name"], m["intent"], m["dmg"], m["hits"], m.get("str", 0))
            for m in x["monsters"]]
    print(f"  floor {x['floor']} turn {x['turn']}: "
          f"pred_unblocked={x['predicted']['unblocked']:.1f} "
          f"actual_lost={x['actual']['hp_lost']} delta={x['delta']['hp']} "
          f"block={x['player']['block']}")
    print(f"    lineup: {mons}")
