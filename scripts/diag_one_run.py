"""Launch ONE game instance capturing stdout to diagnose potion/campfire decisions."""
import os
import sys
import subprocess
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parallel_real_run import _quarantine, Worker

OUT = r"c:\made_in_AI\slay\logs\diag_one_run.log"


def main():
    w = Worker(1)
    _quarantine(w.dir)
    cmd = [r"D:\SteamLibrary\steamapps\common\SlayTheSpire\jre\bin\java.exe",
           "-jar", r"D:\SteamLibrary\steamapps\workshop\content\646570\1605060445\ModTheSpire.jar",
           "--mods", "basemod,stsai", "--skip-launcher"]
    f = open(OUT, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=w.dir, stdout=f, stderr=subprocess.STDOUT)
    print("launched pid", proc.pid, "logging to", OUT, flush=True)
    try:
        proc.wait(timeout=900)
    except subprocess.TimeoutExpired:
        proc.kill()
    f.close()
    print("exit code", proc.poll())


if __name__ == "__main__":
    main()
