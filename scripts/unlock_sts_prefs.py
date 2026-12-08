"""Unlock all Slay the Spire characters, cards, relics, and Final Act (Act 4).

In Slay the Spire (`desktop-1.0.jar`):
  - `UnlockTracker.refresh()` locks 36 cards and 24 relics unless marked `"2"`
    in `preferences/STSUnlocks` (plus `UnlockLevel` 5 in `STSUnlockProgress`
    for `retroactiveUnlock()`).
  - Crucially, Ironclad's shared relic pool includes 10 relics unlocked by
    playing Silent (`Art of War`, `The Courier`, `Pandora's Box`, `Du-Vu Doll`,
    `Smiling Mask`, `Tiny Chest`), Defect (`Turnip`), and Watcher (`Akabeko`,
    `CeramicFish`, `StrikeDummy`). If only Ironclad is leveled, those relics
    stay permanently locked out of real Ironclad runs.
  - `Settings.setFinalActAvailability()` enables Act 4 (Ruby/Emerald/Sapphire
    keys + Act 4 Door) ONLY when `preferences/STSPlayer` has `IRONCLAD_WIN`,
    `THE_SILENT_WIN`, and `DEFECT_WIN` all set to `"true"`.

Usage:
    python scripts/unlock_sts_prefs.py                    # Steam + _sts_instances/p*
    python scripts/unlock_sts_prefs.py --check-only       # Audit without writing
    python scripts/unlock_sts_prefs.py <pref_dir> [...]   # Specific directories
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

STEAM_PREFS_DIR = Path(r"D:\SteamLibrary\steamapps\common\SlayTheSpire\preferences")
INST_ROOT = Path(r"C:\made_in_AI\slay\_sts_instances")
ORIG_STEAM_BACKUP_DIR = INST_ROOT / "_orig_steam_prefs_backup"

# Verified verbatim from com.megacrit.cardcrawl.core.Settings.setFinalActAvailability()
REQUIRED_PLAYER_FLAGS: Dict[str, str] = {
    "IRONCLAD_WIN": "true",
    "THE_SILENT_WIN": "true",
    "DEFECT_WIN": "true",
    "IRONCLAD_SPIRITS": "1",
    "THE_SILENT_SPIRITS": "1",
    "DEFECT_SPIRITS": "1",
    "WATCHER_SPIRITS": "1",
}

UNLOCK_PROGRESS_CLASSES = ("IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER")

# Verified verbatim from com.megacrit.cardcrawl.unlock.UnlockTracker.refresh()
UNLOCK_CHARACTERS = ("The Silent", "Defect", "Watcher")

UNLOCK_CARDS = (
    # Ironclad (9)
    "Heavy Blade",
    "Spot Weakness",
    "Limit Break",
    "Wild Strike",
    "Evolve",
    "Immolate",
    "Havoc",
    "Sentinel",
    "Exhume",
    # Silent (9)
    "Bane",
    "Catalyst",
    "Corpse Explosion",
    "Cloak And Dagger",
    "Accuracy",
    "Storm of Steel",
    "Concentrate",
    "Setup",
    "Grand Finale",
    # Defect (9)
    "Rebound",
    "Undo",
    "Echo Form",
    "Turbo",
    "Sunder",
    "Meteor Strike",
    "Hyperbeam",
    "Recycle",
    "Core Surge",
    # Watcher (9)
    "Prostrate",
    "Blasphemy",
    "Devotion",
    "ForeignInfluence",
    "Alpha",
    "MentalFortress",
    "SpiritShield",
    "Wish",
    "Wireheading",
)

UNLOCK_RELICS = (
    # Ironclad (6)
    "Omamori",
    "Prayer Wheel",
    "Shovel",
    "Blue Candle",
    "Dead Branch",
    "Singing Bowl",
    # Silent (6 - all shared / boss pools)
    "Art of War",
    "The Courier",
    "Pandora's Box",
    "Du-Vu Doll",
    "Smiling Mask",
    "Tiny Chest",
    # Defect (6 - Turnip is shared Rare)
    "Cables",
    "DataDisk",
    "Emotion Chip",
    "Runic Capacitor",
    "Turnip",
    "Symbiotic Virus",
    # Watcher (6 - Akabeko, CeramicFish, StrikeDummy are shared)
    "Akabeko",
    "Yang",
    "CeramicFish",
    "StrikeDummy",
    "TeardropLocket",
    "CloakClasp",
)

IRONCLAD_SHARED_NON_IC_UNLOCK_RELICS = (
    "Art of War",
    "The Courier",
    "Pandora's Box",
    "Du-Vu Doll",
    "Smiling Mask",
    "Tiny Chest",
    "Turnip",
    "Akabeko",
    "CeramicFish",
    "StrikeDummy",
)

ALL_UNLOCK_KEYS = UNLOCK_CHARACTERS + UNLOCK_CARDS + UNLOCK_RELICS


def _read_pref_json(path: Path) -> Dict[str, str]:
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in preference file {path}, got {type(data).__name__}")
    return {str(k): str(v) for k, v in data.items()}


def _write_pref_json(path: Path, data: Dict[str, str]) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _safe_int(val: object, default: int = 0) -> int:
    try:
        return int(str(val).strip())
    except Exception:
        return default


def audit_preferences(pref_dir: str | Path) -> Dict[str, List[str]]:
    """Return missing keys per preference file without modifying disk."""
    pdir = Path(pref_dir)
    missing: Dict[str, List[str]] = {"STSPlayer": [], "STSUnlockProgress": [], "STSUnlocks": []}

    player = _read_pref_json(pdir / "STSPlayer")
    for k, v in REQUIRED_PLAYER_FLAGS.items():
        if player.get(k) != v:
            missing["STSPlayer"].append(k)

    prog = _read_pref_json(pdir / "STSUnlockProgress")
    for cls in UNLOCK_PROGRESS_CLASSES:
        if _safe_int(prog.get(f"{cls}UnlockLevel"), -1) < 5:
            missing["STSUnlockProgress"].append(f"{cls}UnlockLevel")

    unlocks = _read_pref_json(pdir / "STSUnlocks")
    for k in ALL_UNLOCK_KEYS:
        if unlocks.get(k) != "2":
            missing["STSUnlocks"].append(k)

    return missing


def ensure_unlocked_preferences(
    pref_dir: str | Path,
    *,
    sync_backup: bool = True,
) -> Dict[str, List[str]]:
    """Idempotently merge all character/relic/card unlocks & Final Act flags.

    Preserves existing player alias, profile name, stats, settings, and prior
    keys. Also keeps `.backUp` files synchronized so LibGDX `SaveHelper` cannot
    fall back to locked snapshots.
    """
    pdir = Path(pref_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"Preference directory does not exist: {pdir}")

    changed: Dict[str, List[str]] = {"STSPlayer": [], "STSUnlockProgress": [], "STSUnlocks": []}

    # 1. STSPlayer (Final Act win flags + Neow Spirits)
    player_path = pdir / "STSPlayer"
    player = _read_pref_json(player_path)
    for k, v in REQUIRED_PLAYER_FLAGS.items():
        if player.get(k) != v:
            player[k] = v
            changed["STSPlayer"].append(k)
    if changed["STSPlayer"] or not player_path.is_file():
        _write_pref_json(player_path, player)
    if sync_backup:
        bak = pdir / "STSPlayer.backUp"
        if changed["STSPlayer"] or not bak.is_file() or _read_pref_json(bak) != player:
            _write_pref_json(bak, player)

    # 2. STSUnlockProgress (UnlockLevel=5 across all 4 characters)
    prog_path = pdir / "STSUnlockProgress"
    prog = _read_pref_json(prog_path)
    for cls in UNLOCK_PROGRESS_CLASSES:
        lvl_key = f"{cls}UnlockLevel"
        if _safe_int(prog.get(lvl_key), -1) < 5:
            prog[lvl_key] = "5"
            changed["STSUnlockProgress"].append(lvl_key)
        cost_key = f"{cls}CurrentCost"
        if cost_key not in prog:
            prog[cost_key] = "2500"
            changed["STSUnlockProgress"].append(cost_key)
        for stat_suffix in ("Progress", "TotalScore", "HighScore"):
            sk = f"{cls}{stat_suffix}"
            if sk not in prog:
                prog[sk] = "0"
    if changed["STSUnlockProgress"] or not prog_path.is_file():
        _write_pref_json(prog_path, prog)
    if sync_backup:
        bak = pdir / "STSUnlockProgress.backUp"
        if changed["STSUnlockProgress"] or not bak.is_file() or _read_pref_json(bak) != prog:
            _write_pref_json(bak, prog)

    # 3. STSUnlocks (All 3 characters, 36 cards, 24 relics)
    unlocks_path = pdir / "STSUnlocks"
    unlocks = _read_pref_json(unlocks_path)
    for k in ALL_UNLOCK_KEYS:
        if unlocks.get(k) != "2":
            unlocks[k] = "2"
            changed["STSUnlocks"].append(k)
    if changed["STSUnlocks"] or not unlocks_path.is_file():
        _write_pref_json(unlocks_path, unlocks)
    if sync_backup:
        bak = pdir / "STSUnlocks.backUp"
        if changed["STSUnlocks"] or not bak.is_file() or _read_pref_json(bak) != unlocks:
            _write_pref_json(bak, unlocks)

    return changed


def backup_dir_once(src_dir: Path, backup_dir: Path) -> bool:
    """Copy src_dir to backup_dir only if backup_dir does not exist yet."""
    if backup_dir.exists() or not src_dir.is_dir():
        return False
    backup_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, backup_dir)
    return True


def _default_target_dirs(include_steam: bool, include_instances: bool) -> List[Path]:
    targets: List[Path] = []
    if include_steam and STEAM_PREFS_DIR.is_dir():
        targets.append(STEAM_PREFS_DIR)
    if include_instances and INST_ROOT.is_dir():
        for p in sorted(glob.glob(str(INST_ROOT / "p*" / "preferences"))):
            path = Path(p)
            if path.is_dir():
                targets.append(path)
    return targets


def main(argv: List[str] | None = None) -> int:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    ap = argparse.ArgumentParser(description="Unlock all relics, cards, characters, and Act 4 in STS preferences.")
    ap.add_argument("dirs", nargs="*", help="Optional explicit preference directories.")
    ap.add_argument("--steam", action="store_true", help="Include main Steam preferences directory.")
    ap.add_argument("--instances", action="store_true", help="Include _sts_instances/p*/preferences directories.")
    ap.add_argument("--check-only", action="store_true", help="Report missing unlocks without modifying files.")
    args = ap.parse_args(argv)

    if args.dirs:
        targets = [Path(d) for d in args.dirs]
        if args.steam or args.instances:
            targets.extend(_default_target_dirs(args.steam, args.instances))
    else:
        inc_steam = args.steam or (not args.steam and not args.instances)
        inc_inst = args.instances or (not args.steam and not args.instances)
        targets = _default_target_dirs(inc_steam, inc_inst)

    if not targets:
        print("[UNLOCK] No preference directories found.", flush=True)
        return 1

    any_missing = False
    for pdir in targets:
        if args.check_only:
            miss = audit_preferences(pdir)
            total = sum(len(v) for v in miss.values())
            if total:
                any_missing = True
            print(f"[AUDIT] {pdir}: missing={ {k: len(v) for k, v in miss.items()} }", flush=True)
        else:
            if pdir == STEAM_PREFS_DIR:
                if backup_dir_once(STEAM_PREFS_DIR, ORIG_STEAM_BACKUP_DIR):
                    print(f"[BACKUP] Saved original Steam preferences to {ORIG_STEAM_BACKUP_DIR}", flush=True)
            chg = ensure_unlocked_preferences(pdir)
            counts = {k: len(v) for k, v in chg.items()}
            print(f"[UNLOCK] {pdir}: updated={counts}", flush=True)

    return 1 if (args.check_only and any_missing) else 0


if __name__ == "__main__":
    raise SystemExit(main())
