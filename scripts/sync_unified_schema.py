#!/usr/bin/env python3
"""Single-source schema validator and Python constant emitter for SlayNext.

Reads `schema/unified_schema.json` and validates exact index/constant parity across:
  - Rust: `slay_next/rust_engine/src/{card.rs,player.rs,preview.rs}`
  - Java: `mod/src/main/java/com/stsai/UnifiedEncoder.java`
  - Python: `slay_next/models/{_schema_constants.py,content_table.py}` & `scripts/check_onnx_contract.py`

Usage:
    python scripts/sync_unified_schema.py --check
    python scripts/sync_unified_schema.py --emit-python
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_PATH = ROOT / "schema" / "unified_schema.json"
PY_CONSTANTS_PATH = ROOT / "slay_next" / "models" / "_schema_constants.py"

CARD_RS = ROOT / "slay_next" / "rust_engine" / "src" / "card.rs"
PLAYER_RS = ROOT / "slay_next" / "rust_engine" / "src" / "player.rs"
PREVIEW_RS = ROOT / "slay_next" / "rust_engine" / "src" / "preview.rs"
JAVA_ENCODER = ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "UnifiedEncoder.java"
ONNX_CONTRACT = ROOT / "scripts" / "check_onnx_contract.py"


def _norm_key(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch.isalnum())


def parse_rust_enum(path: Path, enum_name: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    m = re.search(rf"pub enum {re.escape(enum_name)}\s*\{{(.*?)\n\}}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"Could not find `pub enum {enum_name}` in {path}")
    items: list[str] = []
    for raw in m.group(1).splitlines():
        line = raw.split("//")[0].strip().rstrip(",").strip()
        if line:
            items.append(line)
    return items


def _extract_quoted_list(block: str) -> list[str]:
    return re.findall(r'"([^"]+)"', block)


def parse_rust_str_slice(path: Path, const_name: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    m = re.search(
        rf"pub const {re.escape(const_name)}:\s*&\[&str\]\s*=\s*&\[(.*?)\];",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise ValueError(f"Could not find `pub const {const_name}` in {path}")
    return _extract_quoted_list(m.group(1))


def parse_rust_relic_aliases(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    m = re.search(
        r"pub fn canonical_relic_vocab_id\(.*?match norm\.as_str\(\)\s*\{(.*?)\n\s*\};",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise ValueError(f"Could not parse relic aliases in {path}")
    return dict(re.findall(r'"([^"]+)"\s*=>\s*"([^"]+)"', m.group(1)))


def parse_rust_potion_indices(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    m = re.search(
        r"pub fn canonical_potion_idx\(.*?match p\s*\{(.*?)\n\s*\}",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise ValueError(f"Could not parse canonical_potion_idx in {path}")
    return {k: int(v) for k, v in re.findall(r"PotionId::(\w+)\s*=>\s*(\d+)", m.group(1))}


def parse_rust_const_ints(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    for name, val in re.findall(r"pub const ([A-Z0-9_]+):\s*(?:usize|i32|i64)\s*=\s*(\d+)\s*;", text):
        out[name] = int(val)
    return out


def parse_java_string_array(path: Path, field_name: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    m = re.search(
        rf"{re.escape(field_name)}\s*=\s*(?:new String\[\]\s*)?\{{(.*?)\}};",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise ValueError(f"Could not find Java String[] `{field_name}` in {path}")
    return _extract_quoted_list(m.group(1))


def parse_java_float_array_len(path: Path, field_name: str) -> int:
    text = path.read_text(encoding="utf-8")
    m = re.search(
        rf"{re.escape(field_name)}\s*=\s*(?:new float\[\]\s*)?\{{(.*?)\}};",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise ValueError(f"Could not find Java float[] `{field_name}` in {path}")
    vals = [x.strip() for x in m.group(1).split(",") if x.strip()]
    return len(vals)


def parse_java_relic_aliases(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    m = re.search(
        r"(?:private static String canonicalRelicKey|public static int canonicalRelicVocabId)\(String name\)(.*?)Integer pos =",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise ValueError(f"Could not parse canonicalRelicVocabId aliases in {path}")
    return dict(re.findall(r'"([^"]+)"\.equals\(norm\)\)\s*(?:return|aliased\s*=)\s*"([^"]+)"', m.group(1)))


def parse_java_potion_indices(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    m = re.search(
        r"public static int canonicalPotionIdx\(String rawName\)\s*\{(.*?)return 27;\s*\}",
        text,
        flags=re.DOTALL,
    )
    if not m:
        raise ValueError(f"Could not parse canonicalPotionIdx in {path}")
    mapping: dict[str, int] = {}
    for line in m.group(1).splitlines():
        ret_m = re.search(r"return\s+(-?\d+)\s*;", line)
        if not ret_m:
            continue
        idx = int(ret_m.group(1))
        if idx < 0:
            continue
        for k in re.findall(r'"([^"]+)"\.equals\(n\)', line):
            mapping[k] = idx
    return mapping


def parse_java_const_ints(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    for name, val in re.findall(r"(?:public|private) static final int ([A-Z0-9_]+)\s*=\s*(\d+)\s*;", text):
        out[name] = int(val)
    return out


def build_schema_from_rust() -> dict:
    cards = parse_rust_enum(CARD_RS, "CardId")
    potions = parse_rust_enum(PLAYER_RS, "PotionId")
    relics = parse_rust_str_slice(PREVIEW_RS, "CANONICAL_RELICS")
    powers = parse_rust_str_slice(PREVIEW_RS, "CANONICAL_POWERS")
    relic_aliases = parse_rust_relic_aliases(PREVIEW_RS)
    rc = parse_rust_const_ints(PREVIEW_RS)

    return {
        "schema_version": 1,
        "constants": {
            "vocab_size": rc["UNIFIED_VOCAB_SIZE"],
            "content_dim": 24,
            "wire_bytes": rc["UNIFIED_WIRE_BYTES"],
            "n_core": rc["UNIFIED_N_CORE"],
            "tok_feat_dim": rc["UNIFIED_TOK_FEAT_DIM"],
            "n_pools": rc["UNIFIED_N_POOLS"],
            "pool_cap": rc["UNIFIED_POOL_CAP"],
            "pool_feat_dim": rc["UNIFIED_POOL_FEAT_DIM"],
            "n_cands": rc["UNIFIED_N_CANDS"],
            "cand_feat_dim": rc["UNIFIED_CAND_FEAT_DIM"],
            "priv_dim": rc["UNIFIED_PRIV_DIM"],
            "pw_cap": rc["UNIFIED_PW_CAP"],
            "pw_feat_dim": rc["UNIFIED_PW_FEAT_DIM"],
            "mv_cap": rc["UNIFIED_MV_CAP"],
            "mv_feat_dim": rc["UNIFIED_MV_FEAT_DIM"],
            "public_onnx_inputs": 13,
            "priv_onnx_inputs": 0,
            "bases": {
                "card": rc["UNIFIED_CARD_BASE"],
                "monster": rc["UNIFIED_MONSTER_BASE"],
                "potion": rc["UNIFIED_POTION_BASE"],
                "relic": rc["UNIFIED_RELIC_BASE"],
                "event": rc["UNIFIED_EVENT_BASE"],
                "room": rc["UNIFIED_ROOM_BASE"],
                "boss": rc["UNIFIED_BOSS_BASE"],
                "action": rc["UNIFIED_ACTION_BASE"],
                "power": rc["UNIFIED_POWER_BASE"],
            },
        },
        "cards": cards,
        "potions": potions,
        "relics": relics,
        "powers": powers,
        "relic_aliases": relic_aliases,
    }


def render_python_constants(schema: dict) -> str:
    c = schema["constants"]
    b = c["bases"]

    def _fmt_tuple(items: list[str], cols: int = 5) -> str:
        lines: list[str] = []
        for i in range(0, len(items), cols):
            chunk = ", ".join(json.dumps(x) for x in items[i : i + cols])
            lines.append(f"    {chunk},")
        return "\n".join(lines)

    alias_lines = "\n".join(
        f"    {json.dumps(k)}: {json.dumps(v)}," for k, v in schema["relic_aliases"].items()
    )

    return (
        '"""Auto-generated from `schema/unified_schema.json` by `scripts/sync_unified_schema.py`.\n\n'
        'DO NOT EDIT BY HAND. Update `schema/unified_schema.json` and run:\n'
        '    python scripts/sync_unified_schema.py --emit-python\n'
        '"""\n'
        "from __future__ import annotations\n\n"
        f"VOCAB_SIZE: int = {c['vocab_size']}\n"
        f"CONTENT_DIM: int = {c['content_dim']}\n"
        f"UNIFIED_WIRE_BYTES: int = {c['wire_bytes']}\n"
        f"PUBLIC_ONNX_INPUTS: int = {c['public_onnx_inputs']}\n"
        f"PRIV_ONNX_INPUTS: int = {c['priv_onnx_inputs']}\n\n"
        f"UNIFIED_CARD_BASE: int = {b['card']}\n"
        f"UNIFIED_MONSTER_BASE: int = {b['monster']}\n"
        f"UNIFIED_POTION_BASE: int = {b['potion']}\n"
        f"UNIFIED_RELIC_BASE: int = {b['relic']}\n"
        f"UNIFIED_EVENT_BASE: int = {b['event']}\n"
        f"UNIFIED_ROOM_BASE: int = {b['room']}\n"
        f"UNIFIED_BOSS_BASE: int = {b['boss']}\n"
        f"UNIFIED_ACTION_BASE: int = {b['action']}\n"
        f"UNIFIED_POWER_BASE: int = {b['power']}\n\n"
        "CANONICAL_POTIONS: tuple[str, ...] = (\n"
        f"{_fmt_tuple(schema['potions'], cols=5)}\n"
        ")\n\n"
        "CANONICAL_POWERS: tuple[str, ...] = (\n"
        f"{_fmt_tuple(schema['powers'], cols=8)}\n"
        ")\n\n"
        "CANONICAL_RELICS: tuple[str, ...] = (\n"
        f"{_fmt_tuple(schema['relics'], cols=5)}\n"
        ")\n\n"
        "RELIC_ALIASES: dict[str, str] = {\n"
        f"{alias_lines}\n"
        "}\n"
    )


def check_all(schema: dict) -> list[str]:
    errors: list[str] = []
    c = schema["constants"]
    b = c["bases"]

    def _eq(label: str, got, expected) -> None:
        if got != expected:
            errors.append(f"{label}: expected {expected!r}, got {got!r}")

    # 1. Rust checks
    _eq("rust card.rs CardId", parse_rust_enum(CARD_RS, "CardId"), schema["cards"])
    if schema["cards"][-1] != "Unknown":
        errors.append(f"schema cards[-1] must be 'Unknown', got {schema['cards'][-1]!r}")
    _eq("rust player.rs PotionId", parse_rust_enum(PLAYER_RS, "PotionId"), schema["potions"])
    _eq("rust preview.rs CANONICAL_RELICS", parse_rust_str_slice(PREVIEW_RS, "CANONICAL_RELICS"), schema["relics"])
    _eq("rust preview.rs CANONICAL_POWERS", parse_rust_str_slice(PREVIEW_RS, "CANONICAL_POWERS"), schema["powers"])
    _eq("rust preview.rs relic_aliases", parse_rust_relic_aliases(PREVIEW_RS), schema["relic_aliases"])

    rust_pot_idx = parse_rust_potion_indices(PREVIEW_RS)
    for idx, pname in enumerate(schema["potions"]):
        if pname not in rust_pot_idx or rust_pot_idx[pname] != idx:
            errors.append(f"rust preview.rs canonical_potion_idx[{pname}]={rust_pot_idx.get(pname)} != {idx}")

    rc = parse_rust_const_ints(PREVIEW_RS)
    rust_const_map = {
        "UNIFIED_VOCAB_SIZE": c["vocab_size"],
        "UNIFIED_WIRE_BYTES": c["wire_bytes"],
        "UNIFIED_N_CORE": c["n_core"],
        "UNIFIED_TOK_FEAT_DIM": c["tok_feat_dim"],
        "UNIFIED_N_POOLS": c["n_pools"],
        "UNIFIED_POOL_CAP": c["pool_cap"],
        "UNIFIED_POOL_FEAT_DIM": c["pool_feat_dim"],
        "UNIFIED_N_CANDS": c["n_cands"],
        "UNIFIED_CAND_FEAT_DIM": c["cand_feat_dim"],
        "UNIFIED_PRIV_DIM": c["priv_dim"],
        "UNIFIED_PW_CAP": c["pw_cap"],
        "UNIFIED_PW_FEAT_DIM": c["pw_feat_dim"],
        "UNIFIED_MV_CAP": c["mv_cap"],
        "UNIFIED_MV_FEAT_DIM": c["mv_feat_dim"],
        "UNIFIED_CARD_BASE": b["card"],
        "UNIFIED_MONSTER_BASE": b["monster"],
        "UNIFIED_POTION_BASE": b["potion"],
        "UNIFIED_RELIC_BASE": b["relic"],
        "UNIFIED_EVENT_BASE": b["event"],
        "UNIFIED_ROOM_BASE": b["room"],
        "UNIFIED_BOSS_BASE": b["boss"],
        "UNIFIED_ACTION_BASE": b["action"],
        "UNIFIED_POWER_BASE": b["power"],
    }
    for k, exp in rust_const_map.items():
        _eq(f"rust preview.rs {k}", rc.get(k), exp)

    # 2. Java checks
    _eq("java UnifiedEncoder CARD_ENUM_NAMES", parse_java_string_array(JAVA_ENCODER, "CARD_ENUM_NAMES"), schema["cards"])
    _eq("java UnifiedEncoder CANONICAL_RELICS", parse_java_string_array(JAVA_ENCODER, "CANONICAL_RELICS"), schema["relics"])
    _eq("java UnifiedEncoder CANONICAL_POWERS", parse_java_string_array(JAVA_ENCODER, "CANONICAL_POWERS"), schema["powers"])
    _eq("java UnifiedEncoder relic_aliases", parse_java_relic_aliases(JAVA_ENCODER), schema["relic_aliases"])
    _eq(
        "java UnifiedEncoder POTION_ENCODED_VALS len",
        parse_java_float_array_len(JAVA_ENCODER, "POTION_ENCODED_VALS"),
        len(schema["potions"]),
    )

    jc = parse_java_const_ints(JAVA_ENCODER)
    java_const_map = {
        "UNIFIED_VOCAB_SIZE": c["vocab_size"],
        "UNIFIED_WIRE_BYTES": c["wire_bytes"],
        "N_CORE": c["n_core"],
        "TOK_FEAT_DIM": c["tok_feat_dim"],
        "N_POOLS": c["n_pools"],
        "POOL_CAP": c["pool_cap"],
        "POOL_FEAT_DIM": c["pool_feat_dim"],
        "N_CANDS": c["n_cands"],
        "CAND_FEAT_DIM": c["cand_feat_dim"],
        "PW_CAP": c["pw_cap"],
        "PW_FEAT_DIM": c["pw_feat_dim"],
        "MV_CAP": c["mv_cap"],
        "MV_FEAT_DIM": c["mv_feat_dim"],
        "UNKNOWN_CARD_IDX": len(schema["cards"]) - 1,
        "UNIFIED_CARD_BASE": b["card"],
        "UNIFIED_MONSTER_BASE": b["monster"],
        "UNIFIED_POTION_BASE": b["potion"],
        "UNIFIED_RELIC_BASE": b["relic"],
        "UNIFIED_EVENT_BASE": b["event"],
        "UNIFIED_ROOM_BASE": b["room"],
        "UNIFIED_BOSS_BASE": b["boss"],
        "UNIFIED_ACTION_BASE": b["action"],
        "UNIFIED_POWER_BASE": b["power"],
    }
    for k, exp in java_const_map.items():
        _eq(f"java UnifiedEncoder {k}", jc.get(k), exp)

    java_pot_idx = parse_java_potion_indices(JAVA_ENCODER)
    for idx, pname in enumerate(schema["potions"]):
        if pname == "UnknownPotion":
            continue
        nk = _norm_key(pname)
        # Allow stripped `"potion"` aliases in Java (e.g. "elixir", "distilledchaos", "fairyinabottle")
        got = java_pot_idx.get(nk)
        if got != idx:
            errors.append(f"java UnifiedEncoder canonicalPotionIdx[{pname}/{nk}]={got} != {idx}")

    # 3. Python checks
    if not PY_CONSTANTS_PATH.exists():
        errors.append(f"Missing {PY_CONSTANTS_PATH} (run --emit-python)")
    else:
        from slay_next.models import _schema_constants as sc  # noqa: E402
        from slay_next.models import content_table as ct  # noqa: E402

        _eq("py _schema_constants VOCAB_SIZE", sc.VOCAB_SIZE, c["vocab_size"])
        _eq("py _schema_constants CONTENT_DIM", sc.CONTENT_DIM, c["content_dim"])
        _eq("py _schema_constants UNIFIED_WIRE_BYTES", sc.UNIFIED_WIRE_BYTES, c["wire_bytes"])
        _eq("py _schema_constants PUBLIC_ONNX_INPUTS", sc.PUBLIC_ONNX_INPUTS, c["public_onnx_inputs"])
        _eq("py _schema_constants PRIV_ONNX_INPUTS", sc.PRIV_ONNX_INPUTS, c["priv_onnx_inputs"])
        _eq("py _schema_constants CANONICAL_POTIONS", list(sc.CANONICAL_POTIONS), schema["potions"])
        _eq("py _schema_constants CANONICAL_POWERS", list(sc.CANONICAL_POWERS), schema["powers"])
        _eq("py _schema_constants CANONICAL_RELICS", list(sc.CANONICAL_RELICS), schema["relics"])
        _eq("py _schema_constants RELIC_ALIASES", dict(sc.RELIC_ALIASES), schema["relic_aliases"])

        _eq("py content_table VOCAB_SIZE", ct.VOCAB_SIZE, c["vocab_size"])
        _eq("py content_table CONTENT_DIM", ct.CONTENT_DIM, c["content_dim"])
        _eq("py content_table CANONICAL_POWERS", list(ct.CANONICAL_POWERS), schema["powers"])
        _eq("py content_table CANONICAL_RELICS", list(ct.CANONICAL_RELICS), schema["relics"])

    # 4. ONNX public contract check
    from scripts.check_onnx_contract import UNIFIED_PUBLIC_INPUT_SPECS  # noqa: E402

    _eq("onnx UNIFIED_PUBLIC_INPUT_SPECS len", len(UNIFIED_PUBLIC_INPUT_SPECS), c["public_onnx_inputs"])
    priv_names = [name for name, _ in UNIFIED_PUBLIC_INPUT_SPECS if "priv" in name.lower()]
    _eq("onnx UNIFIED_PUBLIC_INPUT_SPECS priv count", len(priv_names), c["priv_onnx_inputs"])

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate Rust, Java, and Python against schema/unified_schema.json")
    parser.add_argument("--emit-python", action="store_true", help="Regenerate slay_next/models/_schema_constants.py from schema/unified_schema.json")
    parser.add_argument("--write-schema", action="store_true", help="Initialize/refresh schema/unified_schema.json from Rust sources")
    args = parser.parse_args()

    if args.write_schema:
        schema = build_schema_from_rust()
        SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
        SCHEMA_PATH.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        print(f"[SCHEMA] Wrote {SCHEMA_PATH} (cards={len(schema['cards'])}, potions={len(schema['potions'])}, relics={len(schema['relics'])}, powers={len(schema['powers'])})")

    if not SCHEMA_PATH.exists():
        print(f"[SCHEMA][ERROR] Missing {SCHEMA_PATH}", file=sys.stderr)
        return 2

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    if args.emit_python:
        PY_CONSTANTS_PATH.write_text(render_python_constants(schema), encoding="utf-8")
        print(f"[SCHEMA] Emitted {PY_CONSTANTS_PATH}")

    if args.check or (not args.emit_python and not args.write_schema):
        errs = check_all(schema)
        if errs:
            print(f"[SCHEMA][FAIL] {len(errs)} drift error(s):", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print(
            "[SCHEMA][OK] Rust + Java + Python parity verified: "
            f"cards={len(schema['cards'])}, potions={len(schema['potions'])}, "
            f"relics={len(schema['relics'])}, powers={len(schema['powers'])}, "
            f"wire={schema['constants']['wire_bytes']}B"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
