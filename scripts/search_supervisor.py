#!/usr/bin/env python3
"""Watchdog supervisor for MCTS Search Server.
Ensures port 18080 remains alive across any C++ edge-case segfaults or exceptions.
"""
import subprocess
import sys
import time

def main():
    cmd = [sys.executable, "scripts/search_server.py", "--port", "18080"]
    print("[SUPERVISOR] Starting MCTS search server watchdog...", flush=True)
    while True:
        try:
            p = subprocess.run(cmd)
            print(f"[SUPERVISOR] search_server.py exited with code {p.returncode}. Restarting in 0.5s...", flush=True)
        except KeyboardInterrupt:
            print("[SUPERVISOR] Shutting down watchdog.")
            break
        except Exception as e:
            print(f"[SUPERVISOR] Error: {e}. Restarting in 0.5s...", flush=True)
        time.sleep(0.5)

if __name__ == "__main__":
    main()
