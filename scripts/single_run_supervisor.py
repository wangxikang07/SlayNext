import subprocess
import time
import json
import glob
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

GAME_DIR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire"
JAVA_EXE = os.path.join(GAME_DIR, r"jre\bin\java.exe")
MTS_JAR = r"D:\SteamLibrary\steamapps\workshop\content\646570\1605060445\ModTheSpire.jar"
RUN_DIR = os.path.join(GAME_DIR, r"runs\IRONCLAD")

def run_single_supervised_game():
    print("=" * 70)
    print("SLAY THE SPIRE - LIVE SUPERVISED SINGLE REAL RUN")
    print("=" * 70)
    
    before_runs = set(glob.glob(os.path.join(RUN_DIR, "*.run")))
    
    cmd = [
        JAVA_EXE,
        "-jar", MTS_JAR,
        "--mods", "basemod,stsai",
        "--skip-launcher"
    ]
    
    print("[SUPERVISOR] Launching Game Client...")
    proc = subprocess.Popen(
        cmd,
        cwd=GAME_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    
    combat_actions_count = 0
    turns_count = 0
    start_time = time.time()
    run_complete = False
    
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            
            line_str = line.strip()
            
            if "[STS-AI]" in line_str:
                safe_str = line_str.encode('ascii', errors='replace').decode('ascii')
                print(safe_str)
                if "Playing" in safe_str or "Using Potion" in safe_str:
                    combat_actions_count += 1
                if "Clicking [END TURN]" in safe_str:
                    turns_count += 1
                    
            if "[STS-AI-RUN-RESULT]" in line_str or "Victory / Defeat Screen" in line_str:
                print("\n[SUPERVISOR] Run completion detected!")
                run_complete = True
                time.sleep(3)
                break
                
            if time.time() - start_time > 180:
                print("\n[SUPERVISOR] Run time limit reached (180s).")
                break
                
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except:
            proc.kill()
            
    print("\n" + "=" * 70)
    print("SINGLE RUN SUPERVISION REPORT")
    print("=" * 70)
    print(f"Total Cards / Potions Played: {combat_actions_count}")
    print(f"Total Combat Turns Taken:     {turns_count}")
    
    after_runs = set(glob.glob(os.path.join(RUN_DIR, "*.run")))
    new_runs = list(after_runs - before_runs)
    if new_runs:
        latest_file = max(new_runs, key=os.path.getmtime)
        with open(latest_file, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        print(f"Latest .run File:      {os.path.basename(latest_file)}")
        print(f"Floor Reached:         {data.get('floor_reached')}")
        print(f"Outcome:               {'VICTORY' if data.get('victory') else 'Defeat by ' + str(data.get('killed_by'))}")
        print(f"Master Deck ({len(data.get('master_deck', []))} cards): {data.get('master_deck')}")
        print(f"Relics Obtained ({len(data.get('relics_obtained', []))} relics): {[r.get('key') for r in data.get('relics_obtained', [])]}")
        print(f"Score:                 {data.get('score')}")
    print("=" * 70)

if __name__ == "__main__":
    run_single_supervised_game()
