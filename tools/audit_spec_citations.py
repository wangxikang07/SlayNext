#!/usr/bin/env python
"""audit_spec_citations.py -- keep docs/plans/2026-11-01-objective-spec.md honest.

That spec cites train_coevolution.py by line number for every objective flag and
by measured number for every claim. Line numbers rot the moment the file is
edited above the parser block, and a spec whose citations point at the wrong line
is worse than one with no citations -- a reader trusts it and stops checking.

So: parse the real add_argument defaults out of the trainer and compare against
the table the spec asserts. Exit 0 if every row matches, 1 otherwise.

Usage:
    python tools/audit_spec_citations.py            # check the table below
    python tools/audit_spec_citations.py --fix-list # print current file:line pairs
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINER = REPO_ROOT / "slay_next" / "training" / "train_coevolution.py"
SPEC = REPO_ROOT / "docs" / "plans" / "2026-11-01-objective-spec.md"

# flag -> (line number asserted by the spec, default value asserted by the spec)
EXPECTED = {
    "--macro-hp-mode": (5460, '"level"'),
    "--macro-heart-potential": (5466, "0.0"),
    "--macro-is-ratio": (5583, "False"),
    "--macro-clip-ratio": (5587, "0.2"),
    "--macro-epochs": (5588, "1"),
    "--macro-campfire-gauge-coef": (5611, "0.005"),
    "--macro-card-gauge-coef": (5615, "0.005"),
    "--scaffold-keys": (5626, "2"),
    "--scaffold-key-mode": (5631, '"rotate"'),
    "--reset-campfire-action-bias": (5567, '""'),
    "--champion-loadout": (5619, '"relics"'),
    "--act4-entry-hp": (5443, '"full"'),
    "--macro-reward": (5450, '"telescope"'),
    "--macro-key-potential": (5474, "0.0"),
}


def find_arguments(lines: list[str]) -> dict[str, tuple[int, str]]:
    """Map flag -> (line number, text of the add_argument call)."""
    found: dict[str, tuple[int, str]] = {}
    for i, line in enumerate(lines, 1):
        if "add_argument" not in line:
            continue
        m = re.search(r'"(\-\-[a-z0-9-]+)"', line)
        if m and m.group(1) not in found:
            found[m.group(1)] = (i, line.strip())
    return found


def default_of(text: str) -> str | None:
    m = re.search(r"default=([^,)]+)", text)
    return m.group(1).strip() if m else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix-list", action="store_true", help="print current file:line pairs and exit")
    args = ap.parse_args(argv)

    lines = TRAINER.read_text(encoding="utf-8", errors="replace").splitlines()
    found = find_arguments(lines)

    if args.fix_list:
        for flag in EXPECTED:
            if flag in found:
                print("%-32s %5d  %s" % (flag, found[flag][0], default_of(found[flag][1])))
            else:
                print("%-32s MISSING" % flag)
        return 0

    bad = 0
    for flag, (line_no, want_default) in EXPECTED.items():
        if flag not in found:
            print("MISSING  %-32s not found in trainer argparse" % flag)
            bad += 1
            continue
        real_line, text = found[flag]
        real_default = default_of(text)
        problems = []
        if real_line != line_no:
            problems.append("line %d -> %d" % (line_no, real_line))
        if real_default != want_default:
            problems.append("default %s -> %s" % (want_default, real_default))
        if problems:
            print("STALE    %-32s %s" % (flag, "; ".join(problems)))
            bad += 1
        else:
            print("ok       %-32s %5d  default=%s" % (flag, real_line, real_default))

    spec_exists = SPEC.exists()
    print("\n%d/%d rows match; spec file %s" % (len(EXPECTED) - bad, len(EXPECTED),
                                                "present" if spec_exists else "MISSING"))
    if bad:
        print("Update EXPECTED (or the spec) -- a citation pointing at the wrong line is worse than none.")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
