"""Atomic model deployment pipeline (fidelity11).

Kills the "stale jar" incident class (two past occurrences: Java changed but
the jar stayed stale; ONNX re-exported but the jar stayed stale). One command
does ALL of:

  1. Export ONNX from a checkpoint (best-student weights) into the mod resources.
  2. Write buildinfo.properties (tag, timestamp, source ckpt, onnx sha256,
     sim version) which gets embedded INTO the jar.
  3. Build + deploy the jar (build_mod.ps1, which now also runs a freshness
     self-check: fails loudly if any source is newer than the deployed jar).
  4. Verify all 5 eval instances actually see the new jar (their mods dirs are
     junctions to the D: game dir — verified, not assumed).
  5. Append a versioned record to logs/deploy_history.json.

Any failed step aborts with a non-zero exit code BEFORE claiming success, so a
"completed" deploy always means the game is running exactly this build.

Usage:
  python scripts/deploy_model.py --tag fidelity11-v1 \
      [--ckpt checkpoints/slaynext_fidelity11/slaynext_best.pt]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
sys.path.insert(0, os.path.join(ROOT, "slay_next", "export"))

MOD_RES = os.path.join(ROOT, "mod", "src", "main", "resources")
ONNX_DEST = os.path.join(MOD_RES, "ai_model.onnx")
MACRO_ONNX_DEST = os.path.join(MOD_RES, "macro_model.onnx")
MACRO_CRITIC_ONNX_DEST = os.path.join(MOD_RES, "macro_critic.onnx")
BUILDINFO = os.path.join(MOD_RES, "buildinfo.properties")
DEPLOY_HISTORY = os.path.join(ROOT, "logs", "deploy_history.json")
DEPLOYED_JAR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire\mods\stsai-mod.jar"
INST_ROOT = r"C:\made_in_AI\slay\_sts_instances"
N_INSTANCES = 5


# Input width every model file must have once it is inside the jar. These are not
# cosmetic: MacroInference.java throws at construction when the macro model is not
# 791 wide (T13), and the battle encoder/export path assumes 460. A stale resource
# (the 2026-10-16 macro_model.onnx is 788) therefore deploys a jar that cannot make
# a single macro decision, and nothing fails until the game is already running.
# A value is the tuple of widths the loader accepts. It is a tuple rather than a
# single int because MacroCriticInference.alignObs (MacroCriticInference.java:74-90)
# deliberately accepts 420 (keys [420..423) sliced off) *and* 423 (full global obs),
# and the trainer builds MacroCritic(obs_dim=423) -- so a 423-wide critic is not a
# violation, it is the current checkpoint's native width. Asserting 420-only here
# would have blocked a correct export while the loader ran it happily.
ONNX_INPUT_CONTRACT = {
    "ai_model.onnx": (492,),
    "macro_model.onnx": (860,),
    "macro_critic.onnx": (420, 423, 491),
}


def allowed_widths(expected):
    """Normalise a contract value (int or tuple) to a tuple of widths."""
    return expected if isinstance(expected, (tuple, list)) else (expected,)


def describe_widths(expected):
    """Human form of a contract value: '791' or 'one of 420, 423'."""
    allowed = allowed_widths(expected)
    if len(allowed) == 1:
        return "%d" % allowed[0]
    return "one of " + ", ".join(str(d) for d in allowed)


def onnx_input_dim(path):
    """Width of the first input of an ONNX file (-1 when the shape is dynamic)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    shape = sess.get_inputs()[0].shape
    dims = [d for d in shape if isinstance(d, int)]
    return int(dims[-1]) if dims else -1


def check_onnx_contract(require_all=False):
    """Abort unless shipped ONNX files match ONNX_INPUT_CONTRACT. Returns {name: dim}.

    When require_all=True, macro_model.onnx and macro_critic.onnx must also be present.
    """
    found = {}
    for name, expected in ONNX_INPUT_CONTRACT.items():
        path = os.path.join(MOD_RES, name)
        if not os.path.exists(path):
            if name == "ai_model.onnx" or require_all:
                fail("missing %s" % path)
            continue
        try:
            dim = onnx_input_dim(path)
        except Exception as e:
            fail("cannot read the input shape of %s: %s" % (path, e))
        found[name] = dim
        if dim not in allowed_widths(expected):
            fail("%s has input dim %d, this build requires %s.\n"
                 "  Re-export from the checkpoint instead of reusing the resource:\n"
                 "  checkpoints/coevolution/*_macro.pt must be 860 wide (Epoch 6); legacy widths fail the build gate.\n"
                 "  Shipping it deploys a jar whose macro decisions all throw at load time."
                 % (name, dim, describe_widths(expected)))
    return found


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def step(n, msg):
    print("[DEPLOY %d/5] %s" % (n, msg), flush=True)


def fail(msg):
    print("[DEPLOY][ABORT] %s" % msg, flush=True)
    sys.exit(1)


def export_onnx_from_ckpt(ckpt_path):
    from export.export_onnx import export_onnx
    export_onnx(ckpt_or_model=ckpt_path, out_paths=[ONNX_DEST, os.path.join(ROOT, "mod", "ai_model.onnx")])


def export_macro_onnx_from_ckpt(macro_ckpt_path):
    from tools.graft_battle_actor_76 import export_grafted_macro_onnx
    export_grafted_macro_onnx(macro_ckpt_path, MACRO_ONNX_DEST)
    pkg_macro = os.path.join(ROOT, "mod", "build", "package", "macro_model.onnx")
    if os.path.exists(os.path.dirname(pkg_macro)):
        import shutil
        shutil.copyfile(MACRO_ONNX_DEST, pkg_macro)


def export_macro_critic_onnx_from_ckpt(macro_ckpt_path):
    from tools.graft_battle_actor_76 import export_grafted_macro_critic_onnx
    export_grafted_macro_critic_onnx(macro_ckpt_path, MACRO_CRITIC_ONNX_DEST)
    pkg_critic = os.path.join(ROOT, "mod", "build", "package", "macro_critic.onnx")
    if os.path.exists(os.path.dirname(pkg_critic)):
        import shutil
        shutil.copyfile(MACRO_CRITIC_ONNX_DEST, pkg_critic)


def record_deployed_checkpoints(ckpt_path, macro_ckpt_path):
    """Copy the two checkpoints this deploy shipped into checkpoints/coevolution/.

    Why: the jar says onnx_sha, but nothing on disk says WHICH .pt produced it. That
    gap made the shipped macro_critic.onnx unverifiable -- tests/test_purge_priority_
    parity.py compares the resource against known checkpoints, and after the
    2026-10-30 deploy the only two candidates were stale (maxdiff 19.2 / 4.15), so a
    perfectly good export failed the test. Recording the source closes it: the
    running build can always be traced back to weights that still exist.
    """
    import shutil
    dest_dir = os.path.join(ROOT, "checkpoints", "coevolution")
    if not os.path.isdir(dest_dir):
        return []
    pairs = (("deployed_battle.pt", ckpt_path), ("deployed_macro.pt", macro_ckpt_path))
    written = []
    for name, src in pairs:
        if not src or not os.path.exists(src):
            continue
        dst = os.path.join(dest_dir, name)
        try:
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copy2(src, dst)
            written.append(dst)
        except OSError as exc:
            print("[DEPLOY][WARN] could not record %s (%s)" % (name, exc), flush=True)
    return written


def _first_not_none(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def ckpt_metadata(ckpt_path):
    try:
        import torch
        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(d, dict):
            # A battle checkpoint names the same things differently: total games
            # live in "done", the champion floor in "best_floor". Unified ckpts
            # store "full_runs_done"/"games_done"/"step" and "best_pure_floor"/"best_search_floor".
            best_pure = d.get("best_pure_floor")
            best_search = d.get("best_search_floor")
            if isinstance(best_pure, (int, float)) and best_pure < 0:
                best_pure = None
            if isinstance(best_search, (int, float)) and best_search < 0:
                best_search = None
            ret = {
                "iter": _first_not_none(d.get("iter"), d.get("done"), d.get("full_runs_done"), d.get("games_done"), d.get("step")),
                "best_score": _first_not_none(d.get("best_score"), d.get("best_floor"), best_pure, best_search),
                "sim_version": d.get("sim_version"),
            }
            if ret["iter"] is None or ret["best_score"] is None:
                for name in ("best_macro.pt", "latest_macro.pt"):
                    macro_path = os.path.join(os.path.dirname(ckpt_path), name)
                    if not os.path.exists(macro_path):
                        continue
                    try:
                        md = torch.load(macro_path, map_location="cpu", weights_only=False)
                        if isinstance(md, dict):
                            ret["iter"] = _first_not_none(ret["iter"], md.get("iter"), md.get("done"))
                            ret["best_score"] = _first_not_none(ret["best_score"], md.get("best_score"), md.get("best_floor"))
                            ret["sim_version"] = ret["sim_version"] or md.get("sim_version")
                    except Exception:
                        pass
                    if ret["iter"] is not None and ret["best_score"] is not None:
                        break
            return ret
    except Exception as e:
        print("[DEPLOY][WARN] ckpt metadata unreadable: %s" % e, flush=True)
    return {}


def write_buildinfo(tag, ckpt_label, onnx_sha, macro_onnx_sha, macro_critic_sha,
                    dims, ckpt_meta=None, timestamp=None, path=None,
                    playout_weights_sha="none", unified_onnx_sha="none"):
    """Write buildinfo.properties and return the dict that was written.

    Two epochs live in one jar and they are not the same epoch:

    * `sim.version` is the epoch of the **rules this build implements** -- the
      Java encoders and the Rust engine rung compiled into the artifact. It is
      read from `slay_next/engine_version.py`, never from a checkpoint. The old
      code used the *checkpoint's* sim_version and fell back to a hardcoded
      "fidelity30-scaling-powers" when the checkpoint had none, which is how a
      jar built for epoch-5 rules could claim to be epoch 3 (see
      docs/plans/2026-10-29-epoch5-curriculum-verdict.md).
    * `ckpt.sim_version` is the epoch the **weights** were trained under. They
      may well be older; recording it separately is what lets a gate say "these
      weights predate these rules" instead of silently blending the two.
    """
    from slay_next.engine_version import SIM_VERSION

    ts = timestamp or dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ckpt_meta = ckpt_meta or {}
    lines = [
        "build.tag=%s" % tag,
        "build.timestamp=%s" % ts,
        "build.ckpt=%s" % ckpt_label,
        "onnx.sha256=%s" % onnx_sha,
        "macro_onnx.sha256=%s" % macro_onnx_sha,
        "macro_critic.sha256=%s" % macro_critic_sha,
        "playout_weights.sha256=%s" % (playout_weights_sha or "none"),
        "unified_onnx.sha256=%s" % (unified_onnx_sha or "none"),
        "ai.input_dim=%d" % dims.get("ai_model.onnx", -1),
        "macro.input_dim=%d" % dims.get("macro_model.onnx", -1),
        "macro_critic.input_dim=%d" % dims.get("macro_critic.onnx", -1),
        "sim.version=%s" % SIM_VERSION,
        "ckpt.sim_version=%s" % (ckpt_meta.get("sim_version") or "unknown"),
        "ckpt.iter=%s" % (ckpt_meta.get("iter") if ckpt_meta.get("iter") is not None else "unknown"),
        "ckpt.best_score=%s" % (ckpt_meta.get("best_score") if ckpt_meta.get("best_score") is not None else "unknown"),
    ]
    with open(path or BUILDINFO, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    return {k: v for k, v in (ln.split("=", 1) for ln in lines)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="version tag, e.g. fidelity11-v1")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "slaynext_fidelity10", "slaynext_best.pt"),
                    help="checkpoint whose (best-student) weights get exported")
    ap.add_argument("--macro-ckpt", default=None,
                    help="macro checkpoint (defaults to best_macro.pt or latest_macro.pt in ckpt dir)")
    ap.add_argument("--skip-export", action="store_true",
                    help="reuse the ONNX already in mod resources (Java-only rebuilds)")
    ap.add_argument("--unified-ckpt", default=None,
                    help="optional Epoch 8 UnifiedNet .pt checkpoint to export as unified_model.onnx")
    args = ap.parse_args()

    macro_ckpt = args.macro_ckpt
    playout_dest = os.path.join(MOD_RES, "playout_weights.json")

    # ---- 1. ONNX export ------------------------------------------------
    if args.skip_export:
        step(1, "skipping ONNX export (reusing %s and %s)" % (ONNX_DEST, MACRO_ONNX_DEST))
        if not os.path.exists(ONNX_DEST):
            fail("no existing ONNX at %s" % ONNX_DEST)
    else:
        step(1, "exporting ONNX from %s" % args.ckpt)
        if not os.path.exists(args.ckpt):
            fail("checkpoint not found: %s" % args.ckpt)
        try:
            export_onnx_from_ckpt(args.ckpt)
        except Exception as e:
            fail("ONNX export failed: %s" % e)

        if not macro_ckpt:
            cand1 = os.path.join(os.path.dirname(args.ckpt), "best_macro.pt")
            cand2 = os.path.join(os.path.dirname(args.ckpt), "latest_macro.pt")
            if os.path.exists(cand1):
                macro_ckpt = cand1
            elif os.path.exists(cand2):
                macro_ckpt = cand2

        if not macro_ckpt or not os.path.exists(macro_ckpt):
            fail("macro checkpoint not found (resolved=%s)" % macro_ckpt)

        step(1, "exporting Macro + MacroCritic ONNX from %s" % macro_ckpt)
        try:
            export_macro_onnx_from_ckpt(macro_ckpt)
        except Exception as e:
            fail("Macro ONNX export failed: %s" % e)
        try:
            export_macro_critic_onnx_from_ckpt(macro_ckpt)
        except Exception as e:
            fail("MacroCritic ONNX export failed: %s" % e)

        playout_candidates = [
            os.path.join(os.path.dirname(macro_ckpt), "best_playout_weights.json"),
            os.path.join(os.path.dirname(macro_ckpt), "playout_weights.json"),
            os.path.join(os.path.dirname(args.ckpt), "best_playout_weights.json"),
            os.path.join(os.path.dirname(args.ckpt), "playout_weights.json"),
        ]
        playout_sidecar = next((p for p in playout_candidates if os.path.exists(p)), None)
        if playout_sidecar is not None:
            import shutil
            shutil.copyfile(playout_sidecar, playout_dest)
            print("[DEPLOY] copied %s into mod resources/playout_weights.json"
                  % os.path.basename(playout_sidecar), flush=True)
        elif os.path.exists(playout_dest):
            os.remove(playout_dest)
            print("[DEPLOY] removed stale playout_weights.json from mod resources (none in ckpt dir)", flush=True)

    onnx_sha = sha256_of(ONNX_DEST)
    macro_onnx_sha = sha256_of(MACRO_ONNX_DEST) if os.path.exists(MACRO_ONNX_DEST) else "none"
    macro_critic_sha = sha256_of(MACRO_CRITIC_ONNX_DEST) if os.path.exists(MACRO_CRITIC_ONNX_DEST) else "none"
    playout_sha = sha256_of(playout_dest) if os.path.exists(playout_dest) else "none"
    meta = ckpt_metadata(args.ckpt) if not args.skip_export else {}
    recorded = record_deployed_checkpoints(args.ckpt, macro_ckpt)
    if recorded:
        print("[DEPLOY] recorded source checkpoints: %s"
              % ", ".join(os.path.basename(p) for p in recorded), flush=True)

    # ---- 1b. model contract (before anything is written or built) ------
    unified_dest = os.path.join(MOD_RES, "unified_model.onnx")
    if args.unified_ckpt:
        if not os.path.exists(args.unified_ckpt):
            fail("unified checkpoint not found: %s" % args.unified_ckpt)
        if not args.skip_export:
            step(1, "exporting Unified ONNX from %s" % args.unified_ckpt)
            from slay_next.export.export_onnx import export_unified_onnx
            from scripts.check_onnx_contract import check_unified_onnx_contract
            export_unified_onnx(args.unified_ckpt, unified_dest, opset=17)
            check_unified_onnx_contract(unified_dest)
        if not meta:
            meta = ckpt_metadata(args.unified_ckpt)
    unified_sha = sha256_of(unified_dest) if os.path.exists(unified_dest) else "none"
    dims = check_onnx_contract(require_all=True)
    print("[DEPLOY 1b/5] onnx input dims ok: %s" % ", ".join(
        "%s=%d" % (k, v) for k, v in sorted(dims.items())), flush=True)

    # ---- 2. hand the build its identity (single writer) ----------------
    # build_mod.ps1 stamps buildinfo.properties from the ONNX bytes it is about to
    # package (scripts/stamp_buildinfo.py), reading tag/ckpt from these env vars.
    # A deploy and a local build therefore cannot disagree about who they are, and
    # only one piece of code formats the file -- the previous split (deploy writes
    # it, build copies whatever it finds) is how a jar ended up claiming to be a
    # deployment whose weights it did not contain.
    from slay_next.engine_version import SIM_VERSION as sim_ver
    os.environ["STSAI_BUILD_TAG"] = args.tag
    if args.unified_ckpt and args.skip_export:
        os.environ["STSAI_BUILD_CKPT"] = os.path.basename(args.unified_ckpt)
    else:
        os.environ["STSAI_BUILD_CKPT"] = (os.path.basename(args.ckpt)
                                          if not args.skip_export else "onnx-reuse")
    if meta.get("sim_version"):
        os.environ["STSAI_BUILD_CKPT_SIM"] = str(meta["sim_version"])
    if meta.get("iter") is not None:
        os.environ["STSAI_BUILD_CKPT_ITER"] = str(meta["iter"])
    if meta.get("best_score") is not None:
        os.environ["STSAI_BUILD_CKPT_SCORE"] = str(meta["best_score"])
    step(2, "build identity handed to build_mod.ps1: tag=%s ckpt=%s ckpt_epoch=%s iter=%s score=%s | "
            "onnx_sha=%s... macro_sha=%s... critic_sha=%s... playout_sha=%s unified_sha=%s" % (
                args.tag, os.environ["STSAI_BUILD_CKPT"],
                os.environ.get("STSAI_BUILD_CKPT_SIM", "unknown"),
                os.environ.get("STSAI_BUILD_CKPT_ITER", "unknown"),
                os.environ.get("STSAI_BUILD_CKPT_SCORE", "unknown"),
                onnx_sha[:12],
                macro_onnx_sha[:12] if macro_onnx_sha != "none" else "none",
                macro_critic_sha[:12] if macro_critic_sha != "none" else "none",
                playout_sha[:12] if playout_sha != "none" else "none",
                unified_sha[:12] if unified_sha != "none" else "none"))

    # ---- 3. build + deploy (with freshness self-check inside) ----------
    step(3, "building and deploying jar (build_mod.ps1)")
    r = subprocess.run(
        ["powershell", "-ExecutionPolicy", "Bypass", "-File", os.path.join(ROOT, "mod", "build_mod.ps1")],
        cwd=ROOT, capture_output=True, text=True)
    tail = "\n".join((r.stdout or "").splitlines()[-12:])
    print(tail, flush=True)
    if r.returncode != 0:
        fail("build_mod.ps1 failed (rc=%d):\n%s" % (r.returncode, (r.stderr or "")[-2000:]))

    # ---- 4. verify: deployed jar identity + instance visibility --------
    step(4, "verifying deployed jar + %d eval instances" % N_INSTANCES)
    if not os.path.exists(DEPLOYED_JAR):
        fail("deployed jar missing: %s" % DEPLOYED_JAR)
    with zipfile.ZipFile(DEPLOYED_JAR) as z:
        names = set(z.namelist())
        for req_entry in ("buildinfo.properties", "card_roles.json", "ai_model.onnx", "macro_model.onnx", "macro_critic.onnx"):
            if req_entry not in names:
                fail("deployed jar is missing required entry: %s" % req_entry)
        if playout_sha != "none" and "playout_weights.json" not in names:
            fail("deployed jar is missing playout_weights.json despite staged sidecar!")
        if unified_sha != "none" and "unified_model.onnx" not in names:
            fail("deployed jar is missing unified_model.onnx despite staged resource!")
        info = z.read("buildinfo.properties").decode("utf-8", "ignore")
    if ("build.tag=%s" % args.tag) not in info or onnx_sha[:16] not in info:
        fail("deployed jar buildinfo does not match this deploy (stale jar!)")
    if macro_onnx_sha[:16] not in info:
        fail("deployed jar buildinfo does not match macro_onnx sha!")
    if macro_critic_sha[:16] not in info:
        fail("deployed jar buildinfo does not match macro_critic sha!")
    if playout_sha != "none" and playout_sha[:16] not in info:
        fail("deployed jar buildinfo does not match playout_weights sha!")
    if unified_sha != "none" and unified_sha[:16] not in info:
        fail("deployed jar buildinfo does not match unified_onnx sha!")

    for i in range(1, N_INSTANCES + 1):
        inst_jar = os.path.join(INST_ROOT, "p%d" % i, "mods", "stsai-mod.jar")
        if not os.path.exists(inst_jar):
            fail("instance p%d cannot see the jar (%s missing) — junction broken?" % (i, inst_jar))
        if os.path.getsize(inst_jar) != os.path.getsize(DEPLOYED_JAR):
            fail("instance p%d jar size mismatch — NOT the deployed jar" % i)
    print("    all %d instances see the new jar (tag=%s)" % (N_INSTANCES, args.tag), flush=True)

    # ---- 5. record ------------------------------------------------------
    # ts used to be a module-level timestamp produced by the buildinfo writer;
    # that writer is now scripts/stamp_buildinfo.py (the build stamps the file from
    # the bytes it packages), so the record has to mint its own.
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    u_rel = None
    if args.unified_ckpt:
        try:
            u_rel = os.path.relpath(os.path.abspath(args.unified_ckpt), ROOT)
        except ValueError:
            u_rel = os.path.abspath(args.unified_ckpt)
    rec = {"date": ts, "tag": args.tag, "ckpt": os.path.basename(args.ckpt),
           "unified_ckpt": os.path.basename(args.unified_ckpt) if args.unified_ckpt else None,
           "unified_ckpt_relpath": u_rel,
           "onnx_sha256": onnx_sha, "macro_onnx_sha256": macro_onnx_sha,
           "macro_critic_onnx_sha256": macro_critic_sha,
           "playout_weights_sha256": playout_sha,
           "unified_onnx_sha256": unified_sha,
           "iter": meta.get("iter"),
           "best_score": meta.get("best_score"), "sim_version": sim_ver}
    hist = []
    if os.path.exists(DEPLOY_HISTORY):
        try:
            hist = json.load(open(DEPLOY_HISTORY, encoding="utf-8"))
        except Exception:
            hist = []
    hist.append(rec)
    json.dump(hist, open(DEPLOY_HISTORY, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    step(5, "record appended to %s (%d deploys)" % (DEPLOY_HISTORY, len(hist)))
    print("[DEPLOY] ATOMIC DEPLOY COMPLETE: tag=%s | the game now runs exactly this build." % args.tag)


if __name__ == "__main__":
    main()
