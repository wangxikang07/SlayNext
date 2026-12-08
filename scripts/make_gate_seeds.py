#!/usr/bin/env python3
"""Generate the fixed seed set a real-game gate is measured on, with provenance.

Why this exists
---------------
`--seeds` was added to the gate so a batch could be replayed, but the files in
data/ are bare {"seeds": [...]} lists: nothing records who made them, from what,
or whether a number was edited afterwards. That defeats the only reason to fix
seeds -- a baseline and a candidate, or two arms, being measured on the SAME
runs, so the difference is the model and not the dungeons.

A file written here is a pure function of (master, n): seed_i is
splitmix64(master + i) folded into [1, 2**31-1], deduplicated by construction.
The derivation is written down instead of delegated to Python's random module,
whose sampling order is an implementation detail and has changed before. That
buys three things:

  * `--check` regenerates the list and fails if the file no longer matches, so a
    hand-edited seed set cannot silently become the baseline;
  * the file records master/n, so the same list can be rebuilt on another
    machine, months later, without this file;
  * a gate run can quote which master it measured on, instead of \"50 seeds\".

Usage
  .venv\\Scripts\\python.exe scripts/make_gate_seeds.py --n 50 --out data/gate_seeds_50.json
  .venv\\Scripts\\python.exe scripts/make_gate_seeds.py --check data/gate_seeds_50.json
  .venv\\Scripts\\python.exe scripts/make_gate_seeds.py --n 50 --master 20261030 --out data/gate_seeds_50.json --force
"""
from __future__ import annotations

import argparse
import json
import os
import sys

SCHEMA = "gate-seeds/1"
GEN_NAME = "scripts/make_gate_seeds.py splitmix64(master+i) mod 2**31"
DEFAULT_MASTER = 20261029
SEED_MAX = 2 ** 31 - 1  # keeps every seed a positive int32, printable and parseable
_M64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    """splitmix64: a fixed, well-mixed 64-bit hash. No library, no version drift."""
    x = (x + 0x9E3779B97F4A7C15) & _M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return (z ^ (z >> 31)) & _M64


def derive_seed(master: int, i: int) -> int:
    """The i-th seed of the set. Deterministic for every Python >= 3.6."""
    return splitmix64((int(master) << 32) ^ (int(i) & 0xFFFFFFFF)) % SEED_MAX + 1


def generate(master: int, n: int) -> list[int]:
    """n distinct seeds. The counter walks forward until n uniques land, so a
    collision costs one extra draw instead of silently shortening the set."""
    out: list[int] = []
    seen: set[int] = set()
    i = 0
    while len(out) < n:
        # The guard sits at the TOP of the loop on purpose: checking it only after a
        # successful append lets a colliding derivation spin forever (found by
        # tests/test_make_gate_seeds.py::test_generate_refuses_to_return_short_sets,
        # which hung until the guard moved here).
        if i > n * 10 + 1000:  # cannot happen with this hash; refuse to spin forever
            raise RuntimeError("seed derivation produced too many collisions")
        s = derive_seed(master, i)
        i += 1
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def build_doc(master: int, n: int, note: str = "", offset: int = 0) -> dict:
    """A whole panel, or a slice of one.

    Slices exist because the 2x25 baseline protocol plays one 50-seed panel in two
    batches. A slice that drops the panel's master is NOT reproducible, so it keeps
    `master` and records `derived_from.offset`: regenerating master and taking rows
    [offset:offset+n] must reproduce the file exactly.
    """
    offset = int(offset)
    doc = {
        "schema": SCHEMA,
        "generator": GEN_NAME,
        "master": int(master),
        "n": int(n),
        "seeds": [str(s) for s in generate(master, offset + n)[offset:]],
    }
    if offset:
        doc["derived_from"] = {"master": int(master), "offset": offset}
    if note:
        doc["note"] = note
    return doc


def check_doc(doc: dict) -> list[str]:
    """Return a list of problems; empty means the file says what it claims.

    A legacy file (bare list, or a dict without master/generator) is NOT
    reproducible, so it is reported as a problem rather than waved through --
    the whole point is knowing whether today's baseline can be rebuilt.
    """
    problems: list[str] = []
    if isinstance(doc, list):
        return ["file is a bare seed list: it records no master and cannot be reproduced"]
    if not isinstance(doc, dict):
        return ["file is not a JSON object or list"]
    seeds = doc.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        return ["file has no non-empty 'seeds' list"]
    master = doc.get("master")
    if master is None:
        return ["file records no 'master': the set cannot be regenerated"]
    if doc.get("schema") != SCHEMA:
        problems.append("schema is %r, expected %r" % (doc.get("schema"), SCHEMA))
    derived = doc.get("derived_from") or {}
    try:
        offset = int(derived.get("offset") or 0)
        if int(derived.get("master", master)) != int(master):
            problems.append("derived_from.master %r disagrees with master %r"
                            % (derived.get("master"), master))
        expected = [str(s) for s in generate(int(master), offset + len(seeds))[offset:]]
    except (TypeError, ValueError):
        return problems + ["'master' is not an integer"]
    got = [str(s).strip() for s in seeds]
    if got != expected:
        bad = [(i, g, e) for i, (g, e) in enumerate(zip(got, expected)) if g != e]
        problems.append("seeds do not match splitmix64(master=%d, offset=%d): %d of %d differ, first at "
                        "index %d (%s != %s)"
                        % (int(master), offset, len(bad), len(got), bad[0][0], bad[0][1], bad[0][2]))
    if len(set(got)) != len(got):
        problems.append("seed list contains duplicates")
    return problems


def describe(path: str) -> str:
    """One-line provenance for a gate log, e.g.
    'data/gate_seeds_50.json: 50 seeds, master=20261029 (reproducible)'."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as exc:
        return "%s: unreadable (%s)" % (path, exc)
    if not isinstance(doc, dict):
        return "%s: legacy list, no master (NOT reproducible)" % path
    n = len(doc.get("seeds") or [])
    problems = check_doc(doc)
    if problems:
        return "%s: %d seeds, provenance BROKEN -- %s" % (path, n, problems[0])
    off = (doc.get("derived_from") or {}).get("offset") or 0
    if off:
        return "%s: %d seeds, slice offset=%d of master=%s (reproducible)" % (
            path, n, off, doc.get("master"))
    return "%s: %d seeds, master=%s (reproducible)" % (path, n, doc.get("master"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate/verify a fixed gate seed set with provenance")
    ap.add_argument("--n", type=int, default=50, help="number of seeds (default 50 = 2x25 dual)")
    ap.add_argument("--master", type=int, default=DEFAULT_MASTER, help="master seed (default %(default)s)")
    ap.add_argument("--out", type=str, default="", help="write the set here (e.g. data/gate_seeds_50.json)")
    ap.add_argument("--note", type=str, default="", help="free-text note stored in the file")
    ap.add_argument("--offset", type=int, default=0,
                    help="write rows [offset:offset+n] of master (a slice of a panel; the file stays "
                         "reproducible because it records derived_from.offset)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    ap.add_argument("--check", type=str, default="", help="verify an existing file instead of writing")
    ap.add_argument("--print", dest="do_print", action="store_true", help="print the seeds to stdout")
    args = ap.parse_args(argv)

    if args.check:
        try:
            with open(args.check, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError) as exc:
            print("[SEEDS] FAIL: cannot read %s (%s)" % (args.check, exc))
            return 2
        problems = check_doc(doc)
        if problems:
            print("[SEEDS] FAIL: %s" % args.check)
            for p in problems:
                print("  - %s" % p)
            return 1
        print("[SEEDS] OK: %s" % describe(args.check))
        return 0

    if args.n < 1:
        print("[SEEDS] --n must be >= 1")
        return 2
    doc = build_doc(args.master, args.n, note=args.note, offset=args.offset)
    if args.do_print:
        print(json.dumps(doc, indent=1))
    if not args.out:
        if not args.do_print:
            print("[SEEDS] nothing to do: pass --out PATH or --print")
            return 2
        return 0
    if os.path.exists(args.out) and not args.force:
        print("[SEEDS] refusing to overwrite %s (pass --force): a gate file that changes under a "
              "baseline is worse than no file at all" % args.out)
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print("[SEEDS] wrote %s" % describe(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
