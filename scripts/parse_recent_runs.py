import os
import sys
import json
import glob
import time

RUNS_DIR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire\runs\IRONCLAD"

def get_recent_runs(limit=10):
    files = glob.glob(os.path.join(RUNS_DIR, "*.run"))
    files.sort(key=os.path.getmtime, reverse=True)
    
    recent = files[:limit]
    results = []
    
    for f in recent:
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fp:
                data = json.load(fp)
                mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(f)))
                results.append({
                    "file": os.path.basename(f),
                    "time": mtime,
                    "floor": data.get("floor_reached", 0),
                    "victory": data.get("victory", False),
                    "killed_by": data.get("killed_by", "Unknown/Victory"),
                    "score": data.get("score", 0),
                    "relics": data.get("relics", []),
                    "playtime": data.get("playtime", 0)
                })
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    return results

if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    runs = get_recent_runs(10)
    print("=" * 65)
    print("SLAY THE SPIRE - OFFICIAL RUNS HISTORY (LATEST 10 RUNS)")
    print("=" * 65)
    print(f"{'#':<3} | {'Timestamp':<19} | {'Floor':<6} | {'Status':<8} | {'Killed By':<16} | {'Score'}")
    print("-" * 65)
    
    total_floors = 0
    victories = 0
    
    for i, r in enumerate(runs, 1):
        status = "VICTORY" if r["victory"] else "Defeat"
        print(f"{i:<3} | {r['time']:<19} | Floor {r['floor']:<2} | {status:<8} | {r['killed_by']:<16} | {r['score']}")
        total_floors += r["floor"]
        if r["victory"]:
            victories += 1
            
    print("=" * 65)
    if runs:
        avg_floor = total_floors / len(runs)
        print(f"Total Runs Evaluated: {len(runs)}")
        print(f"Average Floor Reached: {avg_floor:.2f} Floors")
        print(f"Max Floor Reached:     {max(r['floor'] for r in runs)} Floors")
        print(f"Act 1 Clear Rate:      {sum(1 for r in runs if r['floor'] >= 16) / len(runs) * 100.0:.1f}%")
        print(f"Victory Rate:          {victories / len(runs) * 100.0:.1f}%")
    print("=" * 65)
