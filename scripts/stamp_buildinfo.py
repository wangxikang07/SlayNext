#!/usr/bin/env python3
"""Stamp buildinfo.properties from the ONNX bytes a build is about to package.

Why this is generated instead of committed
------------------------------------------
`mod/src/main/resources/buildinfo.properties` used to be a tracked file. It said

    build.tag=coevolve-20k-step8192-act4
    sim.version=fidelity36-act4-heart-epoch2

while the tree's engine was epoch 5 and `macro_model.onnx` next to it was 788
wide. `build_mod.ps1` copied the file verbatim into every jar it produced, so a
local build carried a *deployment's* identity -- and `real_gate.py` believed it,
which is exactly the "a floor belongs to weights AND rules" failure that the
gate's identity guard exists to catch. A generated file cannot lie about the
bytes beside it: this reads the three ONNX files and hashes them.

The epoch split (see `deploy_model.write_buildinfo`)
----------------------------------------------------
`sim.version` is the epoch of the rules compiled into this jar
(`slay_next.engine_version.SIM_VERSION`); `ckpt.sim_version` is the epoch the
weights were trained under, which may be older.

Exit codes: 0 = stamped, 1 = could not stamp (missing battle model etc).
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from deploy_model import (  # noqa: E402
    BUILDINFO, MOD_RES, onnx_input_dim, sha256_of, write_buildinfo)

MODEL_FILES = ("ai_model.onnx", "macro_model.onnx", "macro_critic.onnx")
DIM_KEYS = {"ai_model.onnx": "ai.input_dim",
            "macro_model.onnx": "macro.input_dim",
            "macro_critic.onnx": "macro_critic.input_dim"}
SHA_KEYS = {"ai_model.onnx": "onnx.sha256",
            "macro_model.onnx": "macro_onnx.sha256",
            "macro_critic.onnx": "macro_critic.sha256"}


def measure(res_dir=None):
    """Return ({file: sha256 or 'none'}, {file: input dim or -1}) for the models present.

    A missing `ai_model.onnx` is a hard error: a jar without a battle model is
    broken, and stamping it would produce a confident identity for it. Missing
    macro files are tolerated in standalone measure calls and stamped as `none`/"-1".
    """
    res_dir = res_dir or MOD_RES
    if not os.path.exists(os.path.join(res_dir, MODEL_FILES[0])):
        raise FileNotFoundError("no %s in %s: nothing to stamp"
                                % (MODEL_FILES[0], res_dir))
    shas, dims = {}, {}
    for name in MODEL_FILES:
        path = os.path.join(res_dir, name)
        if os.path.exists(path):
            shas[name] = sha256_of(path)
            dims[name] = onnx_input_dim(path)
        else:
            shas[name] = "none"
            dims[name] = -1
    playout_path = os.path.join(res_dir, "playout_weights.json")
    shas["playout_weights.json"] = sha256_of(playout_path) if os.path.exists(playout_path) else "none"
    unified_path = os.path.join(res_dir, "unified_model.onnx")
    shas["unified_model.onnx"] = sha256_of(unified_path) if os.path.exists(unified_path) else "none"
    return shas, dims


def stamp(res_dir=None, tag="local-build", ckpt_label="local-build",
          ckpt_meta=None, timestamp=None, out=None):
    """Write buildinfo.properties for the models in `res_dir`. Returns the dict."""
    res_dir = res_dir or MOD_RES
    shas, dims = measure(res_dir)
    info = write_buildinfo(
        tag=tag,
        ckpt_label=ckpt_label,
        onnx_sha=shas["ai_model.onnx"],
        macro_onnx_sha=shas["macro_model.onnx"],
        macro_critic_sha=shas["macro_critic.onnx"],
        dims={name: dims[name] for name in MODEL_FILES},
        ckpt_meta=ckpt_meta,
        timestamp=timestamp,
        path=out or (BUILDINFO if res_dir == MOD_RES else os.path.join(res_dir, "buildinfo.properties")),
        playout_weights_sha=shas.get("playout_weights.json", "none"),
        unified_onnx_sha=shas.get("unified_model.onnx", "none"),
    )
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--res-dir", default=None,
                    help="directory holding the .onnx files (default: mod resources)")
    ap.add_argument("--tag", default=os.environ.get("STSAI_BUILD_TAG") or "local-build",
                    help="build identity; a local build says so instead of borrowing a deploy's")
    ap.add_argument("--ckpt", default=os.environ.get("STSAI_BUILD_CKPT") or "local-build",
                    help="source checkpoint label")
    ap.add_argument("--ckpt-sim", default=os.environ.get("STSAI_BUILD_CKPT_SIM") or None,
                    help="epoch the weights were trained under (default: unknown)")
    ap.add_argument("--ckpt-iter", default=os.environ.get("STSAI_BUILD_CKPT_ITER") or None,
                    help="checkpoint iteration / games completed (default: unknown)")
    ap.add_argument("--ckpt-score", default=os.environ.get("STSAI_BUILD_CKPT_SCORE") or None,
                    help="checkpoint best score (default: unknown)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    meta = {}
    if args.ckpt_sim:
        meta["sim_version"] = args.ckpt_sim
    if args.ckpt_iter and str(args.ckpt_iter).lower() != "unknown":
        meta["iter"] = args.ckpt_iter
    if args.ckpt_score and str(args.ckpt_score).lower() != "unknown":
        meta["best_score"] = args.ckpt_score
    try:
        info = stamp(res_dir=args.res_dir, tag=args.tag, ckpt_label=args.ckpt,
                     ckpt_meta=meta)
    except Exception as e:  # noqa: BLE001 - any failure means "this jar has no identity"
        print("[BUILDINFO][ABORT] cannot stamp build identity: %s: %s"
              % (type(e).__name__, e), flush=True)
        return 1
    if not args.quiet:
        print("[BUILDINFO] stamped tag=%s sim.version=%s ckpt.sim_version=%s | "
              "ai=%s macro=%s critic=%s playout=%s"
              % (info["build.tag"], info["sim.version"], info["ckpt.sim_version"],
                 info["onnx.sha256"][:12],
                 info["macro_onnx.sha256"][:12] if info["macro_onnx.sha256"] != "none" else "none",
                 info["macro_critic.sha256"][:12] if info["macro_critic.sha256"] != "none" else "none",
                 info["playout_weights.sha256"][:12] if info.get("playout_weights.sha256", "none") != "none" else "none"),
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
