import json
import glob

def analyze():
    files = glob.glob('_sts_instances/p*/telemetry.jsonl')
    print(f"Found {len(files)} telemetry files")
    
    act2_battles = {}
    
    for fpath in files:
        with open(fpath, 'r', encoding='utf-8') as f:
            cur_fight = None
            cur_fight_monsters = []
            start_hp = 0
            end_hp = 0
            turns = 0
            prev_floor = -1
            
            for line in f:
                d = json.loads(line)
                fl = d.get('floor', 0)
                turn = d.get('turn', 0)
                p_hp = d['player']['hp']
                
                # Fight transition
                if fl != prev_floor or turn == 1:
                    if cur_fight is not None:
                        # Record previous fight
                        key = "+".join(sorted(cur_fight_monsters))
                        dmg_taken = max(0, start_hp - end_hp)
                        if key not in act2_battles:
                            act2_battles[key] = []
                        act2_battles[key].append({
                            "floor": prev_floor,
                            "turns": turns,
                            "dmg_taken": dmg_taken,
                            "start_hp": start_hp,
                            "end_hp": end_hp
                        })
                    
                    cur_fight = fl
                    cur_fight_monsters = [m.get('name', 'Unknown') for m in d.get('monsters', []) if m.get('hp', 0) > 0]
                    start_hp = p_hp
                    turns = turn
                else:
                    turns = max(turns, turn)
                
                end_hp = p_hp
                prev_floor = fl
    
    print("\n=== Real Game Act 2 (and Boss) Combat Damage Summary ===")
    for k, records in sorted(act2_battles.items(), key=lambda x: len(x[1]), reverse=True):
        if len(records) >= 3:
            avg_turns = sum(r['turns'] for r in records) / len(records)
            avg_dmg = sum(r['dmg'] if 'dmg' in r else r['dmg_taken'] for r in records) / len(records)
            floors = [r['floor'] for r in records if r['floor'] >= 16]
            if floors:
                print(f"Monster: {k:35s} | Count: {len(records):3d} | Avg Turns: {avg_turns:.1f} | Avg Dmg Taken: {avg_dmg:.1f} | Floors: {min(floors)}-{max(floors)}")

if __name__ == '__main__':
    analyze()
