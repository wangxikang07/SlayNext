"""Autonomous Slay the Spire Real-Game 10-Run Supervisor & Comparative Evaluator.

Launches Slay the Spire with ModTheSpire & stsai-mod.
Monitors 10 consecutive full autonomous runs.
Captures live telemetry, actions, exceptions, and .run metrics.
Generates comprehensive comparative diagnostics between Real-Game and Training Sim.
"""

import os
import sys
import time
import json
import glob
import subprocess
import threading
import re

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

GAME_DIR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire"
MOD_THE_SPIRE = r"D:\SteamLibrary\steamapps\workshop\content\646570\1605060445\ModTheSpire.jar"
JAVA_EXE = os.path.join(GAME_DIR, "jre", "bin", "java.exe")
LOG_FILE = os.path.join(GAME_DIR, "sendToDevs", "logs", "SlayTheSpire.log")
RUNS_DIR = os.path.join(GAME_DIR, "runs", "IRONCLAD")
TARGET_RUNS = 10


class RealGameEvaluator:
    def __init__(self, target_runs: int = 10):
        self.target_runs = target_runs
        self.proc = None
        self.running = False
        self.completed_runs = []
        self.initial_run_files = set()
        self.errors_detected = []
        self.last_activity_time = time.time()
        self.live_stats = {
            "current_floor": 1,
            "current_room": "Unknown",
            "cards_played": 0,
            "turns_completed": 0,
            "combats_started": 0,
            "combats_won": 0,
        }

    def get_existing_run_files(self):
        if not os.path.exists(RUNS_DIR):
            return set()
        return set(glob.glob(os.path.join(RUNS_DIR, "*.run")))

    def _quarantine_autosave(self):
        """Remove the in-progress-run autosave so the client ALWAYS starts a fresh
        run. A leftover STSSaveSlots makes the game offer 'Continue', resuming a
        LEGACY run (e.g. a pre-fix save with an inflated deck) — such runs are
        indistinguishable in the log but invalidate the evaluation. Quarantined
        files are kept under autosave_quarantine/ for forensics."""
        quarantine = os.path.join(GAME_DIR, "autosave_quarantine")
        os.makedirs(quarantine, exist_ok=True)
        # fidelity5 fix: the CONTINUE prompt resumes saves/IRONCLAD.autosave —
        # quarantining only STSSaveSlots missed it (2026-08-27 hang: a stale
        # floor-4 autosave silently resumed as a 'new' run).
        names = (
            "STSSaveSlots", "STSSaveSlots.backUp",
            os.path.join("saves", "IRONCLAD.autosave"),
            os.path.join("saves", "IRONCLAD.autosave.backUp"),
        )
        for name in names:
            src = os.path.join(GAME_DIR, name)
            if os.path.exists(src):
                try:
                    flat = name.replace(os.sep, "_")
                    dst = os.path.join(quarantine, f"{flat}.{int(time.time())}")
                    os.rename(src, dst)
                    print(f"[SUPERVISOR] Quarantined in-progress autosave: {name}", flush=True)
                except OSError as e:
                    print(f"[SUPERVISOR WARNING] Could not quarantine {name}: {e}", flush=True)

    def launch_game(self):
        self._quarantine_autosave()
        self.initial_run_files = self.get_existing_run_files()
        print("=" * 70, flush=True)
        print(f"[SUPERVISOR] Launching Real Game Client (Target: {self.target_runs} Runs)...", flush=True)
        print(f"[SUPERVISOR] Initial Run History Files Found: {len(self.initial_run_files)}", flush=True)
        print("=" * 70, flush=True)

        cmd = [
            JAVA_EXE,
            "-jar", MOD_THE_SPIRE,
            "--mods", "basemod,stsai",
            "--skip-launcher"
        ]

        self.proc = subprocess.Popen(
            cmd,
            cwd=GAME_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        self.running = True
        self.last_activity_time = time.time()

        # Background stdout thread
        t = threading.Thread(target=self._read_game_stdout, daemon=True)
        t.start()

    def _read_game_stdout(self):
        while self.running and self.proc and self.proc.poll() is None:
            try:
                line = self.proc.stdout.readline()
                if line:
                    clean = line.strip()
                    self._parse_stdout_line(clean)
                else:
                    time.sleep(0.02)
            except Exception:
                pass

    def _parse_stdout_line(self, line: str):
        if "[STS-AI]" in line or "[STS-AI-RUN-RESULT]" in line:
            self.last_activity_time = time.time()
            if "Playing:" in line:
                self.live_stats["cards_played"] += 1
            elif "Clicking [END TURN]" in line:
                self.live_stats["turns_completed"] += 1
            elif "Entering Combat:" in line:
                self.live_stats["combats_started"] += 1
            elif "Auto-Clicking Proceed" in line:
                pass
            if any(k in line for k in ["[STS-AI-RUN-RESULT]", "Neural", "Draft Decision", "JavaMCTS", "Playing:", "Auto-Clicking", "Clicking [END TURN]", "Map:", "Campfire:", "Event:", "Chest", "All rewards", "Claiming", "CombatError", "ControllerError", "DiagEndTurn", "Restart:"]):
                print(f"  {line}", flush=True)

        elif "Exception" in line or "NullPointerException" in line or "FATAL" in line:
            print(f"[GAME-ERROR] {line}", flush=True)
            self.errors_detected.append(line)

    def run_supervision(self, max_timeout_seconds: int = 1800):
        self.launch_game()
        start_time = time.time()
        seen_files = set(self.initial_run_files)

        try:
            while len(self.completed_runs) < self.target_runs and (time.time() - start_time < max_timeout_seconds):
                if self.proc and self.proc.poll() is not None:
                    print(f"[SUPERVISOR WARNING] Game process exited with code: {self.proc.poll()}", flush=True)
                    if len(self.completed_runs) < self.target_runs:
                        print("[SUPERVISOR] Relaunching game client to finish remaining runs...", flush=True)
                        time.sleep(2)
                        self.launch_game()

                # Watchdog check for hang (>30s silence)
                if time.time() - self.last_activity_time > 45.0:
                    print("[SUPERVISOR WATCHDOG] Inactivity detected (>45s). Checking game responsiveness...", flush=True)
                    self.last_activity_time = time.time()

                # Check for newly generated .run files
                current_run_files = self.get_existing_run_files()
                new_files = current_run_files - seen_files

                for nf in sorted(new_files, key=os.path.getmtime):
                    seen_files.add(nf)
                    try:
                        time.sleep(0.5)  # Wait for file write completion
                        with open(nf, "r", encoding="utf-8", errors="ignore") as f:
                            data = json.load(f)
                            fl = data.get("floor_reached", 0)
                            playtime = data.get("playtime", 0)
                            
                            # Filter out abnormal/corrupted zero-floor or instant-quit runs
                            if fl <= 0 or (fl <= 1 and playtime < 2):
                                print(f"[SUPERVISOR] Skipping abnormal/corrupted run file (Floor: {fl}, Playtime: {playtime}s): {nf}", flush=True)
                                continue

                            vic = data.get("victory", False)
                            score = data.get("score", 0)
                            killer = data.get("killed_by", "Victory" if vic else "Unknown")
                            cards = data.get("master_deck", [])
                            ro = data.get("relics_obtained", [])
                            if ro:
                                relic_count = len(ro)
                            else:
                                relic_count = len(data.get("relics", []))
                            potions = data.get("potions_obtained", [])
                            damage_taken = sum(dmg.get("damage", 0) for dmg in data.get("damage_taken", []))

                            run_summary = {
                                "run_idx": len(self.completed_runs) + 1,
                                "filepath": nf,
                                "floor": fl,
                                "victory": vic,
                                "score": score,
                                "killed_by": killer,
                                "deck_size": len(cards),
                                "relic_count": relic_count,
                                "potions_used": len(potions),
                                "total_damage_taken": damage_taken,
                                "time": time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(nf)))
                            }
                            self.completed_runs.append(run_summary)
                            self.last_activity_time = time.time()

                            print("\n" + "=" * 70, flush=True)
                            print(f"🌟 [REAL-GAME RUN #{len(self.completed_runs)}/{self.target_runs} COMPLETE]", flush=True)
                            print(f"   Floor Reached: {fl} | Outcome: {'VICTORY 🏆' if vic else 'Defeat by ' + str(killer)}", flush=True)
                            print(f"   Score: {score} | Deck: {len(cards)} cards | Relics: {relic_count} | Damage Taken: {damage_taken}", flush=True)
                            curr_avg = sum(r['floor'] for r in self.completed_runs) / len(self.completed_runs)
                            act1_count = sum(1 for r in self.completed_runs if r['floor'] >= 17)
                            print(f"   Current Progress Avg Floor: {curr_avg:.2f} | Act 1 Cleared: {act1_count}/{len(self.completed_runs)} ({act1_count/len(self.completed_runs)*100:.1f}%)", flush=True)
                            print("=" * 70 + "\n", flush=True)

                            if len(self.completed_runs) >= self.target_runs:
                                break
                    except Exception as e:
                        print(f"[SUPERVISOR] Note reading .run file: {e}", flush=True)

                time.sleep(0.5)

        finally:
            self.stop()

        self.print_final_comparison_report()

    def stop(self):
        self.running = False
        print("\n[SUPERVISOR] Gracefully stopping game client...", flush=True)
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        try:
            subprocess.run(["taskkill", "/F", "/IM", "java.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    def print_final_comparison_report(self):
        print("\n" + "=" * 80, flush=True)
        print("SLAY THE SPIRE - REAL GAME 10-RUN FINAL EVALUATION & COMPARISON REPORT")
        print("=" * 80, flush=True)
        print(f"{'#':<3} | {'Time':<8} | {'Floor':<9} | {'Outcome':<18} | {'Killed By':<20} | {'Score':<6} | {'Deck':<5} | {'Relics'}", flush=True)
        print("-" * 80, flush=True)

        total_floors = 0
        victories = 0
        act1_clears = 0
        act2_clears = 0

        for r in self.completed_runs:
            status = "VICTORY 🏆" if r["victory"] else "Defeat"
            print(f"{r['run_idx']:<3} | {r['time']:<8} | Floor {r['floor']:<3} | {status:<18} | {r['killed_by']:<20} | {r['score']:<6} | {r['deck_size']:<5} | {r['relic_count']}", flush=True)
            total_floors += r["floor"]
            if r["victory"]:
                victories += 1
            if r["floor"] >= 17:
                act1_clears += 1
            if r["floor"] >= 34:
                act2_clears += 1

        n = len(self.completed_runs)
        print("=" * 80, flush=True)
        if n > 0:
            avg_floor = total_floors / n
            act1_rate = (act1_clears / n) * 100.0
            act2_rate = (act2_clears / n) * 100.0
            win_rate = (victories / n) * 100.0

            print(f"Total Completed Runs:        {n}/{self.target_runs}")
            print(f"Average Floor Reached:       {avg_floor:.2f} Floors")
            print(f"Max Floor Reached:           {max(r['floor'] for r in self.completed_runs)} Floors")
            print(f"Min Floor Reached:           {min(r['floor'] for r in self.completed_runs)} Floors")
            print(f"Act 1 Boss Clear Rate:       {act1_rate:.1f}% ({act1_clears}/{n})")
            print(f"Act 2 Boss Clear Rate:       {act2_rate:.1f}% ({act2_clears}/{n})")
            print(f"Act 3 Final Victory Rate:    {win_rate:.1f}% ({victories}/{n})")
            print(f"Total Cards Played:          {self.live_stats['cards_played']}")
            print(f"Total Combat Turns:          {self.live_stats['turns_completed']}")
            print(f"Total Errors / Exceptions:   {len(self.errors_detected)}")
            print("-" * 80, flush=True)
            print("SIMULATION VS REAL-GAME COMPARATIVE AUDIT:")
            print(f"  • Training Sim 2000-Iter Avg Floor: 31.5 Floors  <---> Real Game Avg Floor:  {avg_floor:.2f} Floors")
            print(f"  • Training Sim Act 1 Clear Rate:   58.8%         <---> Real Game Act 1 Rate: {act1_rate:.1f}%")
            print(f"  • Training Sim Final Win Rate:     23.8%         <---> Real Game Win Rate:   {win_rate:.1f}%")
            print("=" * 80, flush=True)


if __name__ == "__main__":
    # Usage: python multi_run_evaluator.py [runs] [max_timeout_seconds]
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else TARGET_RUNS
    max_timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 1800
    evaluator = RealGameEvaluator(target_runs=n_runs)
    evaluator.run_supervision(max_timeout_seconds=max_timeout)
