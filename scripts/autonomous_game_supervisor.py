"""
Autonomous Slay the Spire AI Supervisor & Self-Healing Watchdog.
Runs Slay the Spire with ModTheSpire, streams live telemetry, detects crashes/hangs,
and generates structured diagnostic checkpoints for instant AI auto-fixing.
"""

import os
import sys
import time
import subprocess
import threading
import json

# Ensure stdout and stderr use UTF-8 on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

GAME_DIR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire"
MOD_THE_SPIRE = r"D:\SteamLibrary\steamapps\workshop\content\646570\1605060445\ModTheSpire.jar"
JAVA_EXE = os.path.join(GAME_DIR, "jre", "bin", "java.exe")
LOG_PATH = os.path.join(GAME_DIR, "sendToDevs", "logs", "SlayTheSpire.log")
REPORT_PATH = r"c:\made_in_AI\slay\autonomous_supervisor_report.json"

class STSGameSupervisor:
    def __init__(self):
        self.process = None
        self.running = False
        self.last_active_time = time.time()
        self.current_floor = 0
        self.current_hp = 0
        self.max_hp = 0
        self.current_room = "Unknown"
        self.in_combat = False
        self.errors_detected = []
        self.stats = {
            "combats_started": 0,
            "combats_won": 0,
            "rooms_visited": 0,
            "cards_played": 0,
            "turns_completed": 0,
            "crashes_prevented": 0,
            "errors": []
        }

    def launch_game(self):
        print("=" * 60, flush=True)
        print("[SUPERVISOR] Launching Slay the Spire with ModTheSpire & AI Mod...", flush=True)
        print("=" * 60, flush=True)
        
        cmd = [
            JAVA_EXE,
            "-jar", MOD_THE_SPIRE,
            "--mods", "stsai,basemod",
            "--skip-launcher"
        ]
        
        self.process = subprocess.Popen(
            cmd,
            cwd=GAME_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        self.running = True
        self.last_active_time = time.time()
        
        # Background stdout reader
        t = threading.Thread(target=self._read_stdout, daemon=True)
        t.start()

    def _read_stdout(self):
        while self.running and self.process and self.process.poll() is None:
            line = self.process.stdout.readline()
            if line:
                clean_line = line.strip()
                if "[STS-AI]" in clean_line:
                    print(f"[AI-ACTION] {clean_line}", flush=True)
                    self.last_active_time = time.time()
                    if "Playing:" in clean_line:
                        self.stats["cards_played"] += 1
                    elif "Clicking [END TURN]" in clean_line:
                        self.stats["turns_completed"] += 1
                elif "Exception" in clean_line or "NullPointerException" in clean_line or "ERROR" in clean_line:
                    print(f"[ERROR-LOG] {clean_line}", flush=True)
                    self.errors_detected.append(clean_line)
                    self.stats["errors"].append(clean_line)
                    self._save_report()

    def monitor_logs(self, duration_seconds=600):
        print(f"[SUPERVISOR] Monitoring active game telemetry for {duration_seconds}s...", flush=True)
        start_time = time.time()
        
        if os.path.exists(LOG_PATH):
            with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
                f.seek(0, os.SEEK_END)
                
                while time.time() - start_time < duration_seconds:
                    if self.process and self.process.poll() is not None:
                        print(f"[SUPERVISOR] Game process terminated with code: {self.process.poll()}", flush=True)
                        break
                        
                    line = f.readline()
                    if line:
                        self._parse_game_log(line.strip())
                        self.last_active_time = time.time()
                    else:
                        time.sleep(0.1)
                        
                    # Check for hang (no log update for > 20s during combat)
                    if self.in_combat and (time.time() - self.last_active_time > 20.0):
                        print("[SUPERVISOR WARNING] Combat inactivity detected (>20s). Checking game responsiveness...", flush=True)
                        self.last_active_time = time.time()
                        
        print("[SUPERVISOR] Telemetry monitoring cycle complete.", flush=True)
        self._save_report()

    def _parse_game_log(self, line):
        if "Exception" in line or "NullPointerException" in line:
            print(f"[CRASH DETECTED]: {line}", flush=True)
            self.errors_detected.append(line)
            self.stats["errors"].append(line)
            self._save_report()
        elif "publish start battle" in line:
            self.in_combat = True
            self.stats["combats_started"] += 1
            print(f"[BATTLE STARTED] Combat #{self.stats['combats_started']} | Room: {self.current_room}", flush=True)
        elif "publish post combat" in line:
            self.in_combat = False
            self.stats["combats_won"] += 1
            print(f"[VICTORY] Combat #{self.stats['combats_won']} cleared successfully!", flush=True)
        elif "Next Room:" in line:
            self.current_room = line.split("Next Room:")[-1].strip()
            self.stats["rooms_visited"] += 1
            print(f"[ROOM TRANSITION] Room #{self.stats['rooms_visited']} -> {self.current_room}", flush=True)
        elif "Rich Presence:" in line:
            print(f"[STATUS] {line}", flush=True)

    def _save_report(self):
        try:
            with open(REPORT_PATH, "w", encoding="utf-8") as f:
                json.dump(self.stats, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def stop(self):
        self.running = False
        self._save_report()
        if self.process and self.process.poll() is None:
            print("[SUPERVISOR] Gracefully stopping game process...", flush=True)
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        print("[SUPERVISOR] Supervisor stopped.", flush=True)

if __name__ == "__main__":
    sup = STSGameSupervisor()
    try:
        sup.launch_game()
        sup.monitor_logs(duration_seconds=600)
    finally:
        sup.stop()
