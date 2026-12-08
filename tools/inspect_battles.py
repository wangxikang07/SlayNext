import json
import glob

for f in glob.glob('_sts_instances/p*/telemetry.jsonl'):
    lines = []
    with open(f, encoding='utf-8', errors='ignore') as fp:
        for l in fp:
            if not l.strip():
                continue
            try:
                r = json.loads(l)
                if r.get('floor') == 33:
                    lines.append(r)
            except Exception:
                pass
    if not lines:
        continue
    cur = []
    battles = []
    last_t = 0
    for l in lines:
        if l.get('t', 0) - last_t > 30000 and cur:
            battles.append(cur)
            cur = []
        cur.append(l)
        last_t = l.get('t', 0)
    if cur:
        battles.append(cur)
    for b in battles[-3:]:
        names = [m['name'] for m in b[0]['monsters']]
        print(f"\n=== Battle in {f}: {names} ===")
        for r in b:
            p = r['player']
            m_info = [(m['name'], m['intent'], m['dmg'], m['hits'], m.get('str', 0), m['hp']) for m in r['monsters']]
            print(f"  T{r['turn']}: HP={p['hp']} Blk={p['block']} PredInc={r['predicted']['incoming']} ActLost={r['actual']['hp_lost']} | M={m_info}")
