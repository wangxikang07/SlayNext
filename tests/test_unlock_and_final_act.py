"""Tests for Slay the Spire relic/card/character unlocks and Act 4 (Final Act) setup."""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import parallel_real_eval as pre  # noqa: E402
import unlock_sts_prefs as usp  # noqa: E402


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_ensure_unlocked_preferences_merges_missing_keys_and_preserves_user_data(tmp_path):
    pdir = tmp_path / "preferences"
    pdir.mkdir()
    _write_json(pdir / "STSPlayer", {"alias": "abc123", "name": "first", "IRONCLAD_SPIRITS": "1", "DMG_DEALT": "42"})
    _write_json(
        pdir / "STSUnlockProgress",
        {
            "IRONCLADProgress": "66",
            "IRONCLADTotalScore": "5616",
            "IRONCLADHighScore": "325",
            "IRONCLADUnlockLevel": "5",
            "IRONCLADCurrentCost": "2500",
        },
    )
    _write_json(pdir / "STSUnlocks", {"The Silent": "2", "Heavy Blade": "2", "Omamori": "2"})

    changed = usp.ensure_unlocked_preferences(pdir)
    assert set(usp.REQUIRED_PLAYER_FLAGS) - {"IRONCLAD_SPIRITS"} <= set(changed["STSPlayer"])
    assert {"THE_SILENTUnlockLevel", "DEFECTUnlockLevel", "WATCHERUnlockLevel"} <= set(changed["STSUnlockProgress"])
    for r in usp.IRONCLAD_SHARED_NON_IC_UNLOCK_RELICS:
        assert r in changed["STSUnlocks"]

    assert usp.audit_preferences(pdir) == {"STSPlayer": [], "STSUnlockProgress": [], "STSUnlocks": []}

    player = _read_json(pdir / "STSPlayer")
    assert player["alias"] == "abc123"
    assert player["name"] == "first"
    assert player["DMG_DEALT"] == "42"
    assert player["IRONCLAD_WIN"] == "true"
    assert player["THE_SILENT_WIN"] == "true"
    assert player["DEFECT_WIN"] == "true"

    prog = _read_json(pdir / "STSUnlockProgress")
    assert prog["IRONCLADTotalScore"] == "5616"
    assert prog["THE_SILENTUnlockLevel"] == "5"
    assert prog["DEFECTUnlockLevel"] == "5"
    assert prog["WATCHERUnlockLevel"] == "5"

    unlocks = _read_json(pdir / "STSUnlocks")
    assert len(usp.UNLOCK_RELICS) == 24
    assert len(usp.UNLOCK_CARDS) == 36
    for key in usp.ALL_UNLOCK_KEYS:
        assert unlocks[key] == "2"

    # Backup files must match so LibGDX SaveHelper never falls back to locked snapshots.
    assert _read_json(pdir / "STSPlayer.backUp") == player
    assert _read_json(pdir / "STSUnlockProgress.backUp") == prog
    assert _read_json(pdir / "STSUnlocks.backUp") == unlocks

    # Second call is a no-op.
    second = usp.ensure_unlocked_preferences(pdir)
    assert second == {"STSPlayer": [], "STSUnlockProgress": [], "STSUnlocks": []}


def test_parallel_real_eval_setup_unlocks_existing_instance_dirs(tmp_path, monkeypatch):
    inst_dir = tmp_path / "p1"
    prefs = inst_dir / "preferences"
    prefs.mkdir(parents=True)
    _write_json(prefs / "STSPlayer", {"name": "first"})
    _write_json(prefs / "STSUnlockProgress", {"IRONCLADUnlockLevel": "5"})
    _write_json(prefs / "STSUnlocks", {"Omamori": "2"})

    monkeypatch.setattr(pre, "INST_ROOT", str(tmp_path))
    out = pre.setup_instance(1)
    assert Path(out) == inst_dir
    assert usp.audit_preferences(prefs) == {"STSPlayer": [], "STSUnlockProgress": [], "STSUnlocks": []}


def test_unlock_and_act4_java_patches_and_guards_present():
    patch_src = (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "STSAIUnlockPatch.java").read_text(
        encoding="utf-8"
    )
    assert 'readBoolFlag("stsai.unlock_all", "STSAI_UNLOCK_ALL", true)' in patch_src
    assert 'readBoolFlag("stsai.final_act", "STSAI_FINAL_ACT", true)' in patch_src
    assert 'UnlockTracker.lockedRelics.clear()' in patch_src
    assert 'Settings.isFinalActAvailable = true;' in patch_src

    bridge_src = (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "ModLifecycleBridge.java").read_text(
        encoding="utf-8"
    )
    assert "CurrentScreen.DOOR_UNLOCK" in bridge_src
    assert "CurrentScreen.NO_INTERACT" in bridge_src


def test_backup_dir_once_is_non_destructive(tmp_path):
    src = tmp_path / "src_prefs"
    src.mkdir()
    _write_json(src / "STSPlayer", {"name": "orig"})
    bak = tmp_path / "bak"

    assert usp.backup_dir_once(src, bak) is True
    assert _read_json(bak / "STSPlayer") == {"name": "orig"}

    _write_json(src / "STSPlayer", {"name": "modified"})
    assert usp.backup_dir_once(src, bak) is False
    assert _read_json(bak / "STSPlayer") == {"name": "orig"}
