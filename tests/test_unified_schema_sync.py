"""Verify Rust, Java, and Python match schema/unified_schema.json bit-for-bit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sync_unified_schema import SCHEMA_PATH, check_all  # noqa: E402


def test_unified_schema_parity_across_rust_java_python() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = check_all(schema)
    assert not errors, "Schema drift detected:\n" + "\n".join(errors)
