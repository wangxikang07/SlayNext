#!/usr/bin/env python3
"""Scan data/ and checkpoints/ to generate data/MANIFEST.json.

Enforces T9:
Produces a comprehensive manifest recording {path, sha256, size, mtime, epoch, purpose, default_for, generated_by}
for all datasets and checkpoints, allowing human annotations from data/manifest_overrides.json.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHECKPOINTS_DIR = ROOT / "checkpoints"
OVERRIDES_FILE = DATA_DIR / "manifest_overrides.json"
MANIFEST_FILE = DATA_DIR / "MANIFEST.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def scan_directory(base_dir: Path, rel_prefix: str, overrides: dict) -> list[dict]:
    items = []
    if not base_dir.exists():
        return items

    for p in sorted(base_dir.rglob("*")):
        if not p.is_file():
            continue
        # Skip git or temporary files
        if p.name.startswith(".") or p.name.endswith(".tmp") or p.name == "MANIFEST.json":
            continue

        rel_path = p.relative_to(ROOT).as_posix()
        stat = p.stat()
        mtime = datetime.datetime.fromtimestamp(stat.st_mtime, tz=datetime.timezone.utc).isoformat()
        file_sha = sha256_file(p)

        meta = overrides.get(rel_path, {})
        entry = {
            "path": rel_path,
            "sha256": file_sha,
            "size": stat.st_size,
            "mtime": mtime,
            "epoch": meta.get("epoch", "unknown"),
            "purpose": meta.get("purpose", "auto-discovered file"),
            "default_for": meta.get("default_for", "none"),
            "generated_by": meta.get("generated_by", "unknown"),
        }
        items.append(entry)
    return items


def make_manifest() -> dict:
    overrides = {}
    if OVERRIDES_FILE.exists():
        try:
            overrides = json.loads(OVERRIDES_FILE.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] Failed to parse overrides file: {e}")

    data_items = scan_directory(DATA_DIR, "data", overrides)
    ckpt_items = scan_directory(CHECKPOINTS_DIR, "checkpoints", overrides)

    all_entries = data_items + ckpt_items
    by_path = {item["path"]: item for item in all_entries}

    manifest = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_files": len(all_entries),
        "data_count": len(data_items),
        "checkpoints_count": len(ckpt_items),
        "files": by_path,
    }

    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Wrote {len(all_entries)} entries to {MANIFEST_FILE}")
    print(f"           Data files:        {len(data_items)}")
    print(f"           Checkpoint files:  {len(ckpt_items)}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    make_manifest()


if __name__ == "__main__":
    main()
