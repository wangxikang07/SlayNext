"""Census of intent flags in dumped real obs vs the snapshot's live intent.

For every monster slot (max 4, matching the Java encoder) in every dumped
decision, compare obs[off+47/48/49] (attack/buff/debuff intent flags) against
the snapshot's m.intent (read live from the real game at dump time).

Intent flags missing from obs while the live intent says otherwise =>
StateEncoder.java read m.intent before it was set (timing), the decisive
proof for the dim-304 defect.
"""
import collections
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INST = os.path.join(ROOT, "_sts_instances")

recs = []
for path in sorted(glob.glob(os.path.join(INST, "p*", "obsdump.jsonl"))):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                recs.append(json.loads(line))
            except Exception:
                continue

tot = atk_flag = buff_flag = debuff_flag = 0
census = collections.Counter()
miss = collections.Counter()
present = collections.Counter()
turn1_by_record = collections.Counter()

for r in recs:
    o = r["obs"]
    for mi, m in enumerate(r["snap"]["monsters"][:4]):
        off = 256 + mi * 50
        tot += 1
        it = str(m.get("intent", "?")).upper()
        census[it] += 1
        a = o[off + 47] > 0.5
        b = o[off + 48] > 0.5
        d = o[off + 49] > 0.5
        atk_flag += a; buff_flag += b; debuff_flag += d
        is_atk = "ATTACK" in it
        if is_atk:
            (present if a else miss)["ATTACK"] += 1
        if it == "BUFF":
            (present if b else miss)["BUFF"] += 1
        if "DEBUFF" in it:
            (present if d else miss)["DEBUFF"] += 1

print(f"monster-steps: {tot}")
print(f"intent census: {dict(census)}")
print(f"obs flag sets: attack={atk_flag} buff={buff_flag} debuff={debuff_flag}")
print(f"flag present when live intent says so: {dict(present)}")
print(f"flag MISSING when live intent says so: {dict(miss)}")
