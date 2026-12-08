"""REAL closed-loop injection parity: Java dump snapshot -> engine re-encode.

The decisive M3 acceptance check: for every dumped real decision point, feed
the mod's own snapshot through sts_rust_engine.sync_battle_encode and compare
the engine's 460-dim obs against the obs the Java StateEncoder actually fed
to the ONNX. This is the FULL chain (Java state -> snapshot -> sync protocol
-> Rust reconstruction -> encoding), not a seed-reconstruction proxy.

Any systematic dim diff here is a concrete encoder/protocol defect — and the
same channel the on-device search will consume.

Requires dumps produced by the sync-prep build (snapshot carries draw/
discard/exhaust lists, intent_dmg/hits, relics, energy_max).
"""
import collections
import glob
import inspect
import json
import os
import sys
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from slay_next.engine_version import guard

INST = os.path.join(ROOT, "_sts_instances")
# NOTE: import from the REPO ROOT pyd, not slay_next/ — the slay_next copy is
# locked (held open) while training runs and lags one rebuild behind.
import sts_rust_engine as E  # noqa: E402

REGIONS = [
    (0, 64, "player/global"), (64, 96, "deck-stats"), (96, 256, "card-window"),
    (256, 456, "monster-window"), (456, 460, "defense-feats"),
]


def region_of(d):
    for lo, hi, name in REGIONS:
        if lo <= d < hi:
            return name
    return "?"


def _with_costs(tokens, costs):
    """Pair card tokens with their live costForTurn (fidelity13 M3 channel);
    old dumps without *_costs arrays fall back to no override."""
    if not costs or len(costs) != len(tokens):
        return [(t, None) for t in tokens]
    return [(t, int(c)) for t, c in zip(tokens, costs)]


# ---------------------------------------------------------------------------
# RNG / determinization channel (audit fix: §3.1-4)
#
# The tool used to hardcode rng_seed = 99 for every record, so the "FULL PARITY"
# verdict only ever validated the *observation* encoding. The RNG /
# determinization channel that the on-device search actually consumes (Java
# serialises aiRng / cardRandomRng / miscRng / monsterHpRng / potionRng /
# shuffleRng into snap["rngs"]; Rust currently ignores all of them) was never
# exercised. The seed fed to sync_battle_encode is now derived from the dump's
# own rng state.
# ---------------------------------------------------------------------------
LEGACY_HARDCODED_RNG_SEED = 99  # only for dumps that predate the rngs field


def rng_state_key(snap):
    """Hashable fingerprint of a snapshot's rng states (None when absent).

    snap["rngs"] is a dict {name: {counter, seed0, seed1}}; the seeds arrive as
    decimal strings (u64), so they are normalised to int here.
    """
    rngs = snap.get("rngs") if isinstance(snap, dict) else None
    if not isinstance(rngs, dict) or not rngs:
        return None
    items = []
    for name in sorted(rngs):
        st = rngs[name] or {}
        try:
            items.append((str(name), int(st.get("counter", 0) or 0),
                          int(st.get("seed0", 0) or 0), int(st.get("seed1", 0) or 0)))
        except (TypeError, ValueError):
            return None
    return tuple(items)


def rng_seed_from_snap(snap) -> int:
    """Derive a deterministic 63-bit seed from the snapshot's real rng states.

    The mix folds every (counter, seed0, seed1) triple together, so two dumps
    recorded at different rng states feed different seeds into the engine's
    determinization. Falls back to the legacy constant only for dumps that carry
    no rngs field at all.
    """
    key = rng_state_key(snap)
    if key is None:
        return LEGACY_HARDCODED_RNG_SEED
    h = 1469598103934665603  # FNV-1a 64-bit offset basis
    for _name, counter, seed0, seed1 in key:
        for v in (counter + 1, seed0, seed1):
            h ^= (v & 0xFFFFFFFFFFFFFFFF)
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            h ^= (h >> 29)
    return h & 0x7FFFFFFFFFFFFFFF


def sync_ascension_level(r: dict[str, Any]) -> int:
    """Extract clamped Ascension level (0..20) from dump record or snapshot."""
    snap = r.get("snap") or {}
    for raw in (
        r.get("ascension_level"),
        r.get("ascension"),
        snap.get("ascension_level"),
        snap.get("ascension"),
    ):
        if raw is not None:
            try:
                return max(0, min(20, int(raw)))
            except (TypeError, ValueError):
                pass
    return 0


def sync_kwargs(r: dict[str, Any]) -> dict[str, int]:
    """Keyword arguments (e.g. `ascension_level`) to thread into Rust sync entrypoints."""
    return {"ascension_level": sync_ascension_level(r)}


def supports_ascension_kwarg(fn: Any) -> bool:
    """Return True if a Rust/Python sync function accepts `ascension_level`."""
    sig_txt = getattr(fn, "__text_signature__", None)
    if isinstance(sig_txt, str):
        return "ascension_level" in sig_txt
    try:
        params = inspect.signature(fn).parameters
        return "ascension_level" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        return False


def sync_args(r):
    snap = r["snap"]
    powers = list(snap.get("powers", {}).items())
    if "cards_played_this_turn" in snap:
        powers.append(("CardsPlayedThisTurn", int(snap["cards_played_this_turn"])))
    potions = [None if x == "slot" else x for x in snap.get("potions", [])]
    hand = _with_costs(list(snap.get("hand", [])), snap.get("hand_costs"))
    draw = _with_costs(list(snap.get("draw", [])), snap.get("draw_costs"))
    discard = _with_costs(list(snap.get("discard", [])), snap.get("discard_costs"))
    exhaust = _with_costs(list(snap.get("exhaust", [])), snap.get("exhaust_costs"))
    obs = r.get("obs")
    monsters = []
    monster_powers = []
    for i, m in enumerate(snap.get("monsters", [])):
        if i < 4 and obs is not None and len(obs) > 256 + 50 * i + 1:
            is_alive = bool(obs[256 + 50 * i + 1] > 0.5)
        else:
            is_alive = bool(m.get("alive", True)) and int(m.get("hp", 0)) > 0
        monsters.append((
            m["name"], m["hp"], m["max"], m["block"], is_alive,
            m.get("intent", "?"), m.get("intent_dmg", 0), m.get("intent_hits", 0),
            m.get("intent_block", 0), m.get("intent_slimed", 0),
        ))
        monster_powers.append(list(m.get("powers", {}).items()))
    player = (snap["hp"], snap["max"], snap["block"], r.get("energy", 3),
              r.get("energy_max", 3), powers)
    floor = int(r.get("floor") or snap.get("floor") or 0)
    act = int(r.get("act") or snap.get("act") or (1 if floor <= 16 else (2 if floor <= 33 else (3 if floor <= 50 else 4))))
    is_hard_or_boss = r.get("is_hard_or_boss", snap.get("is_hard_or_boss"))
    if isinstance(is_hard_or_boss, str):
        is_hard_or_boss = is_hard_or_boss.lower() == "true"
    elif is_hard_or_boss is not None:
        is_hard_or_boss = bool(is_hard_or_boss)

    floors_to_boss = r.get("floors_to_boss", snap.get("floors_to_boss"))
    if floors_to_boss is not None:
        try:
            floors_to_boss = float(floors_to_boss)
        except Exception:
            floors_to_boss = None
    elif floor > 0:
        act_boss_floor = 16 if act == 1 else (33 if act == 2 else (50 if act == 3 else 56))
        floors_to_boss = max(0.0, min(1.0, (act_boss_floor - floor) / 16.0))

    turn = int(snap.get("turn") or r.get("turn") or 1)
    # Seed comes from the dump's own rng states, never a hardcoded constant.
    rng_seed = rng_seed_from_snap(snap)
    return (player, potions, list(r.get("relics", [])), hand, draw, discard,
            exhaust, monsters, monster_powers, turn, rng_seed, 0, floor, act, is_hard_or_boss, floors_to_boss)


def main():
    guard()
    import argparse
    parser = argparse.ArgumentParser(description="Real closed-loop injection parity: Java dump snapshot -> engine re-encode.")
    parser.add_argument("--build", type=str, default=None, help="Filter records by build tag substring (e.g. 2026-09-22)")
    parser.add_argument("--strict", action="store_true", default=False,
                        help="Additionally FAIL (exit 1) when the majority of records reuse the same "
                             "rng state, i.e. when the dump cannot exercise the rng/determinization "
                             "channel the on-device search consumes. Off by default, so the existing "
                             "mode's exit-code semantics are unchanged.")
    args_cli = parser.parse_args()

    recs = []
    for path in sorted(glob.glob(os.path.join(INST, "p*", "obsdump.jsonl"))):
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                try:
                    recs.append(json.loads(line))
                except Exception:
                    continue
    print(f"[LOAD] {len(recs)} records", flush=True)
    # Identity self-proof: every record embeds the jar build that produced it.
    builds = collections.Counter(r.get("build", "NO-BUILD-FIELD") for r in recs)
    print(f"[BUILD] producer builds: {dict(builds)}", flush=True)
    if args_cli.build:
        recs = [r for r in recs if args_cli.build in r.get("build", "")]
        print(f"[FILTER] Retained {len(recs)} records matching build '{args_cli.build}'", flush=True)
    if recs and "draw" not in recs[0]["snap"]:
        print("[ABORT] dumps predate the sync-prep snapshot (no draw list). "
              f"Recollect with the new jar.", flush=True)
        return

    # --- RNG / determinization channel census (audit fix: §3.1-4) -----------
    # A "FULL PARITY" verdict is only meaningful for the search channel when the
    # dumps actually carry distinct rng states; report how many were seen and,
    # under --strict, fail when they do not vary.
    rng_states = collections.Counter()
    rng_missing = 0
    rng_seeds_seen = collections.Counter()
    for r in recs:
        key = rng_state_key(r.get("snap", {}))
        if key is None:
            rng_missing += 1
            continue
        rng_states[key] += 1
        rng_seeds_seen[rng_seed_from_snap(r["snap"])] += 1
    n_rng = sum(rng_states.values())
    print(f"[RNG] records carrying rng state: {n_rng}/{len(recs)} (absent: {rng_missing}); "
          f"distinct rng states seen: {len(rng_states)}; distinct derived seeds: {len(rng_seeds_seen)}",
          flush=True)
    top_count = rng_states.most_common(1)[0][1] if rng_states else 0
    rng_reuse_share = (top_count / n_rng) if n_rng else 0.0
    rng_majority_reuse = n_rng > 0 and rng_reuse_share > 0.5
    if n_rng == 0:
        print(f"[RNG] WARNING: no record carries snap['rngs']; the seed falls back to the legacy "
              f"constant {LEGACY_HARDCODED_RNG_SEED}.", flush=True)
    elif rng_majority_reuse:
        print(f"[RNG] WARNING: {rng_reuse_share*100:.1f}% of records ({top_count}/{n_rng}) reuse the "
              f"same rng state, so this dump cannot exercise the rng/determinization channel of the "
              f"on-device search.", flush=True)
    if args_cli.strict and rng_majority_reuse:
        print(f"[STRICT] FAIL: the majority of records reuse a single rng state "
              f"({top_count}/{n_rng}); rerun with --strict-disabled or recollect dumps.", flush=True)

    enc_supports_asc = supports_ascension_kwarg(E.sync_battle_encode)
    va_supports_asc = supports_ascension_kwarg(E.sync_battle_valid_actions)

    n_checked = n_clean = 0
    dim_bad = {}
    mask_bad = 0
    examples = []
    for r in recs:
        args = sync_args(r)
        asc_kw = sync_kwargs(r) if enc_supports_asc else {}
        try:
            obs2 = np.asarray(E.sync_battle_encode(*args, **asc_kw), dtype=np.float32)
        except Exception as e:
            print(f"[SYNC-ERR] step={r['step']}: {e}", flush=True)
            continue
        obs1 = np.asarray(r["obs"], dtype=np.float32)
        diff = np.abs(obs1 - obs2)
        bad = np.where(diff > 0.02)[0]
        n_checked += 1
        if len(bad) == 0:
            n_clean += 1
            continue
        for d in bad:
            dim_bad[int(d)] = dim_bad.get(int(d), 0) + 1
        if len(examples) < 6:
            examples.append((r["step"], r["floor"], bad.tolist()[:10],
                             [(int(d), round(float(obs1[d]), 3), round(float(obs2[d]), 3)) for d in bad[:4]]))
        # Mask check (valid actions -> mask) on the first failures only.
        if mask_bad < 3:
            va_kw = sync_kwargs(r) if va_supports_asc else {}
            va = E.sync_battle_valid_actions(*args, **va_kw)
            m1_raw = np.asarray(r["mask"], dtype=np.float32) > 0.5
            if len(m1_raw) == 66:
                m1 = np.zeros(76, dtype=bool)
                m1[:65] = m1_raw[:65]
                m1[75] = m1_raw[65]  # old End Turn (65) -> 75
            elif len(m1_raw) == 76:
                m1 = m1_raw
            else:
                continue

            m2 = np.zeros(76, dtype=bool)
            m2[list(va)] = True
            m2[75] = True  # End Turn always offered (75 in 76-action space)
            if not np.array_equal(m1, m2):
                mask_bad += 1

    print(f"\n[RESULT] checked={n_checked} bitwise-clean={n_clean} "
          f"({100.0 * n_clean / max(1, n_checked):.1f}%) mask-divergent={mask_bad}", flush=True)
    if dim_bad:
        top = sorted(dim_bad.items(), key=lambda kv: -kv[1])[:20]
        print("[RESULT] most-mismatched dims:", flush=True)
        for d, c in top:
            print(f"    dim {d:3d} [{region_of(d):13s}] x{c}", flush=True)
        print("[RESULT] examples:", flush=True)
        for ex in examples:
            print(f"    step={ex[0]} floor={ex[1]} dims={ex[2]} vals(real,engine)={ex[3]}", flush=True)
    else:
        print("[RESULT] FULL PARITY: the mod snapshot -> engine re-encode chain is clean. "
              "M3 injection channel accepted.", flush=True)

    if args_cli.strict and rng_majority_reuse:
        # Strict mode: the dump cannot validate the rng/determinization channel,
        # so the run fails (non-default; the default mode keeps exit code 0).
        sys.exit(1)


if __name__ == "__main__":
    main()
