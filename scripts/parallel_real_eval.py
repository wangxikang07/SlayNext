"""Parallel real-game evaluator for Slay the Spire.

Runs N game clients SIMULTANEOUSLY, each in its own isolated working directory,
to parallelize real-game evaluation (~N× speedup vs the sequential
multi_run_evaluator.py).

Key mechanism (verified): STS saves to the WORKING DIRECTORY
(Gdx.files.getLocalStoragePath()), so giving each client its own working
directory isolates saves/preferences/runs — no cross-instance conflict.

To avoid duplicating the ~0.6GB game N times, each instance directory uses
DIRECTORY JUNCTIONS for big read-only dirs (lib, jre, mods) and FILE HARDLINKS
for big read-only files (desktop-1.0.jar, etc.), plus its OWN fresh copies of
the mutable dirs (saves, preferences, runs, autosave_quarantine, sendToDevs).

Usage:
    python parallel_real_eval.py setup <N>          # create instance dirs only
    python parallel_real_eval.py run <total_runs> [max_timeout_s] [N_parallel]
"""

import os
import sys
import time
import json
import glob
import subprocess

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from unlock_sts_prefs import ensure_unlocked_preferences  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

GAME_DIR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire"
MOD_THE_SPIRE = r"D:\SteamLibrary\steamapps\workshop\content\646570\1605060445\ModTheSpire.jar"
JAVA_EXE = os.path.join(GAME_DIR, "jre", "bin", "java.exe")
# Instance dirs MUST live on an NTFS volume: D: is exFAT and cannot host
# junctions/reparse points. C: is NTFS, so instances live on C: and use
# CROSS-VOLUME JUNCTIONS back to the game files on D:.
INST_ROOT = r"C:\made_in_AI\slay\_sts_instances"

# Big read-only dirs -> cross-volume JUNCTION (C: -> D:), no extra space.
# Note: "lib" is only ~1.9MB and contains steam_api64.dll which is written/locked
# at startup by SteamSharedLibraryLoader, so it MUST be an isolated copy per instance!
JUNCTION_DIRS = ["jre", "mods"]
# Files that cannot be junctioned (single files) -> COPY cross-volume.
# desktop-1.0.jar is the big one (~348MB); the rest are tiny.
COPY_FILES = ["desktop-1.0.jar", "mts-launcher.jar", "SlayTheSpire.exe",
              "config.json", "info.displayconfig", "steam_appid.txt", "twitchconfig.txt"]
# Mutable or lock-sensitive dirs copied per instance.
COPY_DIRS = ["preferences", "lib"]
# Fresh empty dirs created per instance (isolated mutable state).
FRESH_DIRS = ["saves", "runs", "autosave_quarantine", "sendToDevs", "betaPreferences"]


def instance_dir(idx: int) -> str:
    return os.path.join(INST_ROOT, f"p{idx}")


def _mklink_junction(link: str, target: str):
    import subprocess as _sp
    r = _sp.run(["cmd", "/c", "mklink", "/J", link, target],
                capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"mklink /J failed ({r.returncode}): {r.stderr.strip() or r.stdout.strip()}")


def setup_instance(idx: int) -> str:
    import shutil
    d = instance_dir(idx)
    if os.path.isdir(d):
        prefs = os.path.join(d, "preferences")
        if os.path.isdir(prefs):
            ensure_unlocked_preferences(prefs)
        return d  # idempotent
    os.makedirs(d)
    # Cross-volume junctions for big read-only dirs (C: -> D:).
    for sub in JUNCTION_DIRS:
        src = os.path.join(GAME_DIR, sub)
        link = os.path.join(d, sub)
        if os.path.isdir(src) and not os.path.exists(link):
            try:
                _mklink_junction(link, src)
            except Exception as e:
                print(f"[SETUP WARNING] junction failed for {sub} ({e}); copying instead", flush=True)
                shutil.copytree(src, link)
    # Files that can't be junctioned -> copy cross-volume.
    for f in COPY_FILES:
        src = os.path.join(GAME_DIR, f)
        dst = os.path.join(d, f)
        if os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
    # preferences copied as a mutable template.
    for sub in COPY_DIRS:
        src = os.path.join(GAME_DIR, sub)
        dst = os.path.join(d, sub)
        if os.path.isdir(src) and not os.path.exists(dst):
            shutil.copytree(src, dst)
    # Ensure all relics/cards/characters and Act 4 (Final Act) are unlocked in each instance.
    prefs = os.path.join(d, "preferences")
    if os.path.isdir(prefs):
        ensure_unlocked_preferences(prefs)
    # Fresh isolated mutable dirs.
    for sub in FRESH_DIRS:
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    os.makedirs(os.path.join(d, "sendToDevs", "logs"), exist_ok=True)
    print(f"[SETUP] Instance dir ready: {d}", flush=True)
    return d


def setup_all(n: int):
    os.makedirs(INST_ROOT, exist_ok=True)
    return [setup_instance(i) for i in range(1, n + 1)]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    mode = sys.argv[1]
    if mode == "setup":
        n = int(sys.argv[2])
        dirs = setup_all(n)
        print(f"[SETUP] {len(dirs)} instance dirs created under {INST_ROOT}")
    elif mode == "run":
        # Import here so 'setup' works even if the evaluator import has deps.
        from parallel_real_run import main as run_main
        total_runs = int(sys.argv[2])
        timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 2400
        n_par = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        run_main(total_runs, timeout, n_par)
    else:
        print(__doc__)
        sys.exit(1)
