"""Refuse to package a jar whose ONNX the Java loader cannot construct.

deploy_model.py already checks this at deploy time, but build_mod.ps1 can be --
and has been -- run on its own: it copies whatever sits in
mod/src/main/resources into the jar and then into the game's mods directory. On
2026-10-16 that directory held a 788-wide macro model while MacroInference
requires 791 (T13), so a standalone build shipped a jar whose macro decisions all
throw before the first floor, and the only smoke test (SmokeTest.java) loaded
ai_model.onnx.

Widths are owned by scripts/deploy_model.py (ONNX_INPUT_CONTRACT); this wrapper
exists so the PowerShell build path and the Python deploy path cannot drift.

Exit codes: 0 = contract satisfied, 1 = violation, 2 = could not measure.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "scripts"))

from deploy_model import (  # noqa: E402
    ONNX_INPUT_CONTRACT, MOD_RES, allowed_widths, describe_widths, onnx_input_dim)


UNIFIED_PUBLIC_INPUT_SPECS = (
    ("tok_ints", 3),
    ("tok_feats", 3),
    ("pool_ids", 3),
    ("pool_feats", 4),
    ("pool_counts", 2),
    ("cand_refs", 3),
    ("cand_feats", 3),
    ("cand_mask", 2),
    ("mode_decision", 2),
    ("pw_ints", 3),
    ("pw_feats", 3),
    ("mv_ints", 3),
    ("mv_feats", 3),
)


def check_unified_onnx_contract(path):
    """Validate optional Epoch 8 `unified_model.onnx` public-only inputs (no `priv` inputs)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    names = [i.name for i in inputs]
    for n in names:
        if "priv" in n.lower():
            raise ValueError(f"Privileged input forbidden in ONNX export: {n}")
    expected_names = [s[0] for s in UNIFIED_PUBLIC_INPUT_SPECS]
    if names != expected_names:
        raise ValueError(f"Unified ONNX inputs {names} != expected {expected_names}")
    for inp, (_, exp_rank) in zip(inputs, UNIFIED_PUBLIC_INPUT_SPECS):
        if len(inp.shape) != exp_rank:
            raise ValueError(f"Unified ONNX input {inp.name} rank {len(inp.shape)} != {exp_rank}")
    return len(names)


def measure(res_dir=None, require_all=False):
    """Return ({name: dim or None}, [violations]). When require_all=True, missing macro/critic also fails."""
    res_dir = res_dir or MOD_RES
    found, bad = {}, []
    for name, expected in ONNX_INPUT_CONTRACT.items():
        path = os.path.join(res_dir, name)
        if not os.path.exists(path):
            found[name] = None
            if name == "ai_model.onnx":
                bad.append("%s is missing: the jar would have no battle model at all" % name)
            elif require_all:
                bad.append("%s is missing: packaged jar requires all 3 Epoch-6 ONNX models" % name)
            continue
        try:
            dim = onnx_input_dim(path)
        except Exception as e:  # noqa: BLE001 - any read failure means "cannot ship"
            found[name] = None
            bad.append("%s could not be read (%s: %s)" % (name, type(e).__name__, e))
            continue
        found[name] = dim
        if dim not in allowed_widths(expected):
            bad.append("%s is %d wide, this build requires %s"
                       % (name, dim, describe_widths(expected)))
    unified_path = os.path.join(res_dir, "unified_model.onnx")
    if os.path.exists(unified_path):
        try:
            found["unified_model.onnx"] = check_unified_onnx_contract(unified_path)
        except Exception as e:  # noqa: BLE001
            found["unified_model.onnx"] = None
            bad.append("unified_model.onnx contract failed (%s: %s)" % (type(e).__name__, e))
    return found, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--res-dir", default=None, help="directory holding the .onnx files (default: mod resources)")
    ap.add_argument("--unified-path", default=None, help="standalone check of a unified_model.onnx file")
    ap.add_argument("--for-build", action="store_true",
                    help="build_mod.ps1 wording: require all 3 ONNX files and say how to re-export")
    ap.add_argument("--require-all", action="store_true",
                    help="fail if macro_model.onnx or macro_critic.onnx is missing")
    ap.add_argument("--quiet", action="store_true", help="print only on failure")
    args = ap.parse_args(argv)

    if args.unified_path:
        try:
            n_in = check_unified_onnx_contract(args.unified_path)
        except Exception as e:  # noqa: BLE001
            print(f"[MODEL-CONTRACT][ABORT] {args.unified_path}: {e}", flush=True)
            return 1
        if not args.quiet:
            print(f"[MODEL-CONTRACT] unified ok: {args.unified_path} (public_inputs={n_in})", flush=True)
        return 0

    found, bad = measure(args.res_dir, require_all=(args.for_build or args.require_all))
    if bad:
        print("[MODEL-CONTRACT][ABORT] refusing to package this jar:", flush=True)
        for b in bad:
            print("  - %s" % b, flush=True)
        if args.for_build:
            print("  Re-export from a checkpoint instead of reusing the resource: the exporter in\n"
                  "  scripts/deploy_model.py writes models matching the Java contract\n"
                  "  (ai_model.onnx=492, macro_model.onnx=860, macro_critic.onnx in {420,423,491}).\n"
                  "  Ensure all 3 ONNX files exist in mod/src/main/resources before building.",
                  flush=True)
        return 1
    if not args.quiet:
        print("[MODEL-CONTRACT] ok: " + ", ".join(
            "%s=%s" % (k, "absent" if v is None else v) for k, v in sorted(found.items())), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
