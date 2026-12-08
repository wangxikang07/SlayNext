"""Offline parity audit for real-game battle obs dumps (fidelity12).

Consumes _sts_instances/p*/obsdump.jsonl produced with STSAI_OBSDUMP=1
(ObsDumper.java) and decides which suspect owns the 15-floor real plateau:

  A. REPLAY: feed every dumped real obs through the SAME deployed ONNX and
     replicate the driver's selection rule; compare to the recorded `chosen`.
  B. POTION HOARDING: for steps where potions are held and legal, compare the
     best potion logit against the End-Turn logit (the behavioral signal).
  C. DISTRIBUTION DRIFT: per-dimension stats of real obs vs a reference batch
     sampled straight from the Rust engine (the training distribution).

Verdict mapping (from the experiment design):
  model degrades on real obs AND dims drift  -> Java encoder guilty
  obs in-distribution but behavior anomalous -> action execution / intent read
  everything clean                           -> monster fidelity / go to search
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INST = os.path.join(ROOT, "_sts_instances")
ONNX = os.path.join(ROOT, "mod", "ai_model.onnx")
END_TURN = 75
ACTION_DIM = 76
OBS_DIM = 460

# Known 460-dim layout regions (test_encoding_parity.py is the source of truth)
REGIONS = [
    (0, 64, "player/global"), (64, 96, "deck-stats"), (96, 256, "card-window"),
    (256, 456, "monster-window"), (456, 460, "defense-feats"),
]


def region_of(d: int) -> str:
    for lo, hi, name in REGIONS:
        if lo <= d < hi:
            return name
    return "?"


def load_dumps():
    recs = []
    for path in sorted(glob.glob(os.path.join(INST, "p*", "obsdump.jsonl"))):
        n0 = len(recs)
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except Exception:
                    continue
        print(f"[DUMP] {path}: {len(recs) - n0} decision records", flush=True)
    return recs


def driver_replicate(logits, mask, energy):
    """Exact replica of AIBattleController's selection rule (minus the
    rule-based safety-potion net, which is flagged separately). Note the
    driver enters the fallback branch when there is no playable card OR
    energy == 0 — even with playable zero-cost cards."""
    best_a, best_v = END_TURN, -1e9
    has_card = False
    for a in range(50):
        if mask[a] > 0.5:
            has_card = True
            if logits[a] > best_v:
                best_v, best_a = logits[a], a
    if has_card and energy > 0:
        return best_a, "card"
    fb_a, fb_v = END_TURN, logits[END_TURN]
    for a in range(ACTION_DIM):
        if 50 <= a < 75:
            if mask[a] > 0.5 and logits[a] > fb_v:
                fb_v, fb_a = logits[a], a
        elif a == END_TURN:
            if logits[a] > fb_v:
                fb_v, fb_a = logits[a], a
        elif mask[a] > 0.5 and logits[a] > fb_v:
            fb_v, fb_a = logits[a], a
    return fb_a, "fallback"


def sim_reference_obs(n_battles=80, max_steps=40):
    """Sample obs straight from the Rust engine — the training distribution.
    Must mirror full-run realities: Ironclad STARTS WITH BurningBlood
    (full_run.rs) and mid-run decks carry upgrades + extra relics, so the
    reference battles include those too (first audit version omitted them
    and produced a false dim-32 drift)."""
    sys.path.insert(0, os.path.join(ROOT, "slay_next"))
    import sts_rust_engine  # noqa: E402

    decks = [
        ["Strike"] * 5 + ["Defend"] * 4 + ["Bash"],
        ["Strike"] * 4 + ["Defend"] * 4 + ["Bash", "Cleave"],
        ["Strike+"] * 3 + ["Strike"] * 2 + ["Defend+"] * 2 + ["Defend"] * 2 + ["Bash+"],
        ["Strike"] * 4 + ["Defend"] * 4 + ["Bash", "Iron Wave", "Shrug It Off"],
        ["Strike_R"] * 4 + ["Defend_R"] * 4 + ["Bash", "Twin Strike", "Pommel Strike"],
        ["Strike"] * 3 + ["Defend"] * 3 + ["Bash", "Carnage", "Uppercut"],
    ]
    encounters = [
        ["Cultist"], ["JawWorm"], ["GremlinNob"], ["Hexaghost"],
        ["TheGuardian"], ["SlimeBoss"], ["Lagavulin"],
        ["Sentry", "Sentry"], ["ExordiumThugs"], ["LargeSlime"],
    ]
    relic_sets = [
        ["BurningBlood"],
        ["BurningBlood", "Vajra"],
        ["BurningBlood", "Anchor"],
        ["BurningBlood", "PreservedInsect"],
        ["BurningBlood", "Orichalcum"],
    ]
    obs_list = []
    rng = np.random.default_rng(42)
    for b in range(n_battles):
        deck = decks[b % len(decks)]
        enc = encounters[b % len(encounters)]
        relics = relic_sets[b % len(relic_sets)]
        try:
            env = sts_rust_engine.RustBattleEnv(deck, enc, 1.0, 1000 + b, relics)
        except Exception as e:
            print(f"[REF] battle {b} construct failed: {e}", flush=True)
            continue
        obs = env.reset()
        for _ in range(max_steps):
            obs_list.append(np.asarray(obs, dtype=np.float32))
            valid = getattr(env, "valid_actions", lambda: list(range(ACTION_DIM)))()
            if not valid:
                break
            a = int(rng.choice(valid))
            try:
                res = env.step(a)
            except Exception:
                break
            obs = res[0] if isinstance(res, tuple) else res
            if getattr(env, "done", False):
                break
    return np.stack(obs_list) if obs_list else None


def main():
    # The engine must be the epoch this code pins (AGENTS.md 2.4); guard() imports it,
    # so ROOT has to be importable first.
    sys.path.insert(0, ROOT)
    from slay_next.engine_version import guard
    guard()
    recs = load_dumps()
    if not recs:
        print("[ABORT] no obsdump.jsonl found under _sts_instances/p*/", flush=True)
        return

    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX)
    in_name = sess.get_inputs()[0].name

    obs_mat = np.stack([np.asarray(r["obs"], dtype=np.float32) for r in recs])
    assert obs_mat.shape[1] == OBS_DIM, f"obs dim {obs_mat.shape[1]} != {OBS_DIM}"
    logits = sess.run(["logits"], {in_name: obs_mat})[0]

    # ---- A. replay agreement ---------------------------------------------
    agree = 0
    disagree_examples = []
    for i, r in enumerate(recs):
        pred, phase = driver_replicate(logits[i], r["mask"], r.get("energy", 3))
        if pred == r["chosen"]:
            agree += 1
        elif len(disagree_examples) < 8:
            disagree_examples.append((i, r["floor"], pred, r["chosen"], phase))
    print(f"\n[A] replay vs recorded chosen: {agree}/{len(recs)} "
          f"({100.0 * agree / len(recs):.1f}%) — low agreement means the safety-net "
          f"or a rule layer intervened (or the dump/logit pipeline diverges)", flush=True)
    for ex in disagree_examples:
        print(f"    step={ex[0]} floor={ex[1]} replay={ex[2]} chosen={ex[3]} phase={ex[4]}", flush=True)

    # ---- B. potion hoarding -----------------------------------------------
    held = pot_legal = endturn_wins = 0
    margins = []
    for i, r in enumerate(recs):
        pots = [x for x in r["snap"]["potions"] if x != "slot"]
        if not pots:
            continue
        held += 1
        pot_idx = [a for a in range(50, 75) if a < len(r["mask"]) and r["mask"][a] > 0.5]
        if not pot_idx:
            continue
        pot_legal += 1
        best_pot = max(logits[i][a] for a in pot_idx)
        et = logits[i][END_TURN]
        if et > best_pot:
            endturn_wins += 1
        margins.append(best_pot - et)
    if pot_legal:
        print(f"\n[B] potion hoarding: steps with potions held={held}, potion legal={pot_legal}, "
              f"EndTurn-logit > best-potion-logit in {endturn_wins}/{pot_legal} "
              f"({100.0 * endturn_wins / pot_legal:.1f}%); mean(potion-ET margin)={np.mean(margins):.3f}", flush=True)

    # ---- C. distribution drift vs training (Rust) distribution -------------
    ref = sim_reference_obs()
    if ref is None or len(ref) == 0:
        print("\n[C] no reference obs collected — skipping drift analysis", flush=True)
        return
    r_mean, r_std = obs_mat.mean(0), obs_mat.std(0)
    s_mean, s_std = ref.mean(0), ref.std(0)
    r_min, r_max = obs_mat.min(0), obs_mat.max(0)
    s_min, s_max = ref.min(0), ref.max(0)

    z = np.abs(r_mean - s_mean) / (s_std + 1e-6)
    oor = ((r_min < s_min - 1e-4) | (r_max > s_max + 1e-4)).astype(int)
    nz = np.where(r_mean != 0)[0]
    zero_real = set(range(OBS_DIM)) - set(nz.tolist())

    print(f"\n[C] drift vs Rust reference ({len(ref)} sim obs):", flush=True)
    order = np.argsort(z)[::-1]
    print("  top-25 drifted dims (|mean_real - mean_sim| / std_sim):", flush=True)
    for d in order[:25]:
        if s_std[d] < 1e-6 and abs(r_mean[d] - s_mean[d]) < 1e-6:
            continue
        print(f"    dim {d:3d} [{region_of(d):13s}] z={z[d]:8.1f}  real={r_mean[d]:+.3f}±{r_std[d]:.3f}  sim={s_mean[d]:+.3f}±{s_std[d]:.3f}", flush=True)
    out_of_range = np.where(oor > 0)[0]
    print(f"  dims with real values outside sim [min,max]: {len(out_of_range)} "
          f"({', '.join(str(int(d)) for d in out_of_range[:40])})", flush=True)
    region_drift = {}
    for d in range(OBS_DIM):
        region_drift.setdefault(region_of(d), []).append(z[d])
    print("  mean |z| by region:", flush=True)
    for name, vals in sorted(region_drift.items()):
        print(f"    {name:13s}: {np.mean(vals):8.1f}", flush=True)

    print("\n[D] snap sanity (first 3 records):", flush=True)
    for r in recs[:3]:
        s = r["snap"]
        print(f"    floor={r['floor']} hp={s['hp']}/{s['max']} block={s['block']} E={r['energy']} "
              f"hand={len(s['hand'])} pots={s['potions']} monsters={[m['name'] for m in s['monsters']]}", flush=True)


if __name__ == "__main__":
    main()
