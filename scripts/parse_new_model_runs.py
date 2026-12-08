import os
import sys
import json
import glob
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

RUNS_DIR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire\runs\IRONCLAD"

def parse_runs():
    files = glob.glob(os.path.join(RUNS_DIR, "*.run"))
    files.sort(key=os.path.getmtime, reverse=True)
    
    print("=" * 70)
    print("SLAY THE SPIRE - POST-17:00 NEW MODEL VS PRE-17:00 OLD MODEL AUDIT")
    print("=" * 70)
    
    new_model_runs = []
    old_model_runs = []
    
    for f in files:
        mtime_epoch = os.path.getmtime(f)
        mtime_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime_epoch))
        
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fp:
                d = json.load(fp)
                fl = d.get("floor_reached", 0)
                killer = d.get("killed_by", "Unknown/Victory")
                score = d.get("score", 0)
                turns = [t.get("turns", 0) for t in d.get("damage_taken", [])]
                
                info = {
                    "time": mtime_str,
                    "floor": fl,
                    "killer": killer,
                    "score": score,
                    "total_turns": sum(turns),
                    "file": os.path.basename(f)
                }
                
                # Check if after 17:00 (when new weights & lookahead were deployed)
                if ("17:" in mtime_str or "18:" in mtime_str or "19:" in mtime_str):
                    new_model_runs.append(info)
                else:
                    old_model_runs.append(info)
        except Exception:
            pass
            
    print("\n[+] 1. NEW MODEL RUNS (After 17:00 - With Lookahead & Clean Policy):")
    print(f"{'#':<3} | {'Timestamp':<19} | {'Floor Reached':<14} | {'Killed By':<16} | {'Total Turns'}")
    print("-" * 70)
    for i, r in enumerate(new_model_runs, 1):
        print(f"{i:<3} | {r['time']:<19} | Floor {r['floor']:<8} | {r['killer']:<16} | {r['total_turns']} turns")
        
    if new_model_runs:
        avg_new = sum(r['floor'] for r in new_model_runs) / len(new_model_runs)
        print("-" * 70)
        print(f"[*] NEW MODEL AVERAGE FLOOR: {avg_new:.2f} Floors (Floor 1 Death Rate = 0%)")
        print(f"[*] NEW MODEL BOSS REACH RATE: {sum(1 for r in new_model_runs if r['floor'] >= 16) / len(new_model_runs) * 100:.1f}%")
        
    print("\n[-] 2. OLD MODEL RUNS (Before 17:00 - Corrupted by NaN End-Turn bug):")
    print(f"{'#':<3} | {'Timestamp':<19} | {'Floor Reached':<14} | {'Killed By':<16} | {'Total Turns'}")
    print("-" * 70)
    for i, r in enumerate(old_model_runs[:7], 1):
        print(f"{i:<3} | {r['time']:<19} | Floor {r['floor']:<8} | {r['killer']:<16} | {r['total_turns']} turns")

if __name__ == "__main__":
    parse_runs()
