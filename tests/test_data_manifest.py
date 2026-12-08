"""Enforces T9: all data/*.pt files must be cataloged in data/MANIFEST.json with provenance."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MANIFEST_FILE = DATA_DIR / "MANIFEST.json"


def test_manifest_exists_and_covers_all_data_pt_files():
    assert MANIFEST_FILE.exists(), "data/MANIFEST.json does not exist. Run python scripts/make_data_manifest.py."

    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    assert "files" in manifest
    files_map = manifest["files"]

    # Check all data/*.pt files
    data_pts = sorted(DATA_DIR.glob("*.pt"))
    assert data_pts, "No .pt files found in data/"

    for pt in data_pts:
        rel = pt.relative_to(ROOT).as_posix()
        assert rel in files_map, f"{rel} is missing from data/MANIFEST.json"
        entry = files_map[rel]
        assert entry["sha256"], f"Missing sha256 for {rel}"
        assert entry["size"] > 0, f"Zero size recorded for {rel}"
        assert entry["mtime"], f"Missing mtime for {rel}"


def test_manifest_answers_heart_discrimination_default_provenance():
    """Verify acceptance criterion:

    From manifest, one can directly answer which file is probe_heart_discrimination.py's
    default loadout pool, which epoch it belongs to, and what its purpose/generation tool is.
    """
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    files_map = manifest["files"]

    act3_loadouts = files_map.get("data/act3_loadouts.pt")
    assert act3_loadouts is not None, "data/act3_loadouts.pt not found in manifest"
    assert "probe_heart_discrimination" in act3_loadouts["default_for"]
    assert act3_loadouts["epoch"] != "unknown"
    assert act3_loadouts["purpose"] != "auto-discovered file"
