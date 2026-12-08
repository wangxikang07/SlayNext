"""Engine-side card valuation, and whether the macro policy agrees with it.

Why: the run is decided by the deck (66 of 100 eval games die in a boss room; the same
22 cards win 0.8% of Act-2 Slavers unupgraded and 80% fully upgraded), and the policy
that picks cards sees one one-hot per candidate. Before rebuilding that policy around
card tokens, we need ground truth: what IS a card worth for this deck right now?

How: full greedy playouts, same leaf, same seeds, with and without the candidate. Each
seed reports one number (100 for a win plus the HP kept) and the delta is the paired
difference, so the SE reflects the pairing rather than the spread of the game. Each deck
also picks its own fight -- the one whose base win rate lands nearest 50% -- because a
fight the deck always wins makes every card score the same, and one it never wins makes
every card score zero.

Workflow:

  1. collect decisions (any short eval with the dump env var set):

     STS_DUMP_CARDREW=scratch/cardrew.jsonl <python> tools/eval_sim_search.py
         --games 8 --mode search --search-prior on --workers 4
         --macro-path scratch/ep12/latest_macro.pt --battle-path scratch/ep12/latest_battle.pt

  2. price the cards and check the policy against them:

     <python> tools/probe_card_value.py --dump scratch/cardrew.jsonl --rank-check
"""
import argparse
import collections
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENGINE = ROOT / "slay_next" / "rust_engine"

# Ascending difficulty, so every deck finds a fight it can half-win.
DEFAULT_FIGHTS = [
    "Cultist",
    "JawWorm",
    "GremlinNob",
    "Hexaghost",
    "SlimeBoss",
    "SlaverBlue,Taskmaster,SlaverRed",
]

DECKS = []


def norm(name):
    """Engine card ids are CamelCase with no spaces, and Flex+ is not Flex."""
    return name.replace(" ", "").replace("-", "").replace("_", "").lower()


def deck_key(cards):
    return "|".join(sorted(cards))


def load_decisions(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn line from a concurrent writer is not a decision
            if rec.get("cands") and rec.get("scores"):
                rows.append(rec)
    return rows


def pick_decks(rows, limit):
    """One decision per distinct deck, biggest decks first.

    Pricing a deck no decision ever had would leave the rank check empty: every
    decision carries its own deck, so we price the decisions we will score.
    """
    seen, chosen = set(), []
    for rec in sorted(rows, key=lambda r: -len(r["deck"])):
        key = deck_key(rec["deck"])
        if key in seen:
            continue
        seen.add(key)
        chosen.append({"label": "d%02d" % len(chosen), "cards": list(rec["deck"]),
                       "key": key, "decision": rec})
        if len(chosen) >= limit:
            break
    return chosen


def build_spec(decks, fights, games, calib_games, target_win, seed_base=0):
    """The contract the Rust probe reads: per-deck candidates, per-deck fight choice."""
    return {
        "games": int(games),
        "seed_base": int(seed_base),
        "fights": [list(f) for f in fights],
        "calib_games": int(calib_games),
        "target_win": float(target_win),
        "decks": [{"label": d["label"], "cards": list(d["cards"]),
                   "candidates": list(d["decision"]["cands"])} for d in decks],
    }


def run_probe(spec, spec_path, timeout=3600):
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    env = dict(os.environ)
    env["STS_CARD_PROBE_IN"] = str(spec_path)
    cmd = ["cargo", "test", "--release", "--lib", "card_value_probe", "--", "--nocapture"]
    proc = subprocess.run(cmd, cwd=str(ENGINE), env=env, capture_output=True, timeout=timeout)
    out = proc.stdout.decode("utf-8", "replace") + proc.stderr.decode("utf-8", "replace")
    rows, fights = [], {}
    for line in out.splitlines():
        if not line.startswith("[CARDV] "):
            continue
        parts = line[len("[CARDV] "):].split(chr(9))
        if len(parts) < 5 or parts[0] == "deck":
            continue
        if parts[1] == "FIGHT":
            fights[parts[0]] = {"fight": parts[2], "base_win": float(parts[3])}
            continue
        rows.append({
            "deck": parts[0],
            "candidate": parts[1],
            "win": float(parts[2]),
            "hp": float(parts[3]),
            "delta": float(parts[4].replace("+", "")),
            "se": float(parts[5]) if len(parts) > 5 else 0.0,
        })
    if not rows:
        sys.stderr.write(out[-3000:])
        raise SystemExit("[CARDV][ABORT] the probe printed no rows")
    return rows, fights


def kendall_tau(a, b):
    """Concordance of two equal-length rankings, in [-1, 1]."""
    n = len(a)
    if n < 2:
        return None
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    total = conc + disc
    return (conc - disc) / total if total else None


def build_labels(probe, decks):
    """Per-decision teacher labels: what the engine thinks, what the policy chose.

    This is the substrate a card-reward distillation would train on, and the reason
    it lives next to the ranking check: the two are the same computation, and the
    policy only agrees with the engine on 25% of decisions, so the disagreement is
    the signal worth exporting. Candidates the probe could not price are dropped
    rather than filled with a guess.
    """
    by_deck = collections.defaultdict(dict)
    for r in probe:
        if r["candidate"] != "BASE":
            by_deck[r["deck"]][norm(r["candidate"])] = float(r["delta"])
    labels = []
    for deck in decks:
        rec = deck.get("decision") or {}
        cands = [str(c) for c in (rec.get("cands") or [])]
        scores = [float(x) for x in (rec.get("scores") or [])]
        deltas = by_deck.get(deck["label"], {})
        idx = [i for i, c in enumerate(cands) if norm(c) in deltas]
        if len(idx) < 2:
            continue
        vals = [deltas[norm(cands[i])] for i in idx]
        best = max(range(len(vals)), key=lambda k: vals[k])
        chosen = rec.get("chosen")
        labels.append({
            "deck": [str(c) for c in (rec.get("deck") or [])],
            "cands": cands,
            "policy_scores": scores,
            "engine_values": {cands[i]: vals[k] for k, i in enumerate(idx)},
            "engine_best": cands[idx[best]],
            "policy_choice": (cands[int(chosen)] if isinstance(chosen, int)
                              and 0 <= int(chosen) < len(cands) else None),
        })
    return labels


def rank_check(probe, labels_path=None, labels_out=None):
    """Does the macro policy prefer the cards the engine prices higher?"""
    by_deck = collections.defaultdict(dict)
    for r in probe:
        if r["candidate"] != "BASE":
            by_deck[r["deck"]][norm(r["candidate"])] = r["delta"]
    taus, top1, n, unpriced = [], 0, 0, 0
    for deck in DECKS:
        rec = deck["decision"]
        deltas = by_deck.get(deck["label"], {})
        idx = [i for i, c in enumerate(rec["cands"]) if norm(c) in deltas]
        if len(idx) < 2:
            unpriced += 1
            continue
        scores = [rec["scores"][i] for i in idx]
        vals = [deltas[norm(rec["cands"][i])] for i in idx]
        tau = kendall_tau(scores, vals)
        if tau is not None:
            taus.append(tau)
        best = max(range(len(vals)), key=lambda k: vals[k])
        n += 1
        if scores[best] == max(scores):
            top1 += 1
    if unpriced:
        print("[RANK] %d decisions had fewer than two priced candidates" % unpriced)
    if not taus:
        print("[RANK] no decision could be scored: the probe did not cover those decks")
        return
    taus.sort()
    mid = taus[len(taus) // 2]
    print("[RANK] decisions that could be scored: %d" % len(taus))
    print("[RANK] Kendall tau vs engine value: mean %+.3f median %+.3f (+ = agrees)"
          % (sum(taus) / len(taus), mid))
    print("[RANK] top-1 agreement: %d/%d = %.1f%%" % (top1, n, 100.0 * top1 / max(n, 1)))
    labels = build_labels(probe, DECKS)
    if labels_out is not None:
        labels_out.extend(labels)
    if labels_path:
        with open(labels_path, "w", encoding="utf-8") as fh:
            for rec in labels:
                fh.write(json.dumps(rec) + chr(10))
        print("[RANK] wrote %d teacher labels to %s" % (len(labels), labels_path))
    return labels


def _score_decisions_with_checkpoint(rows, checkpoint_path):
    """Overwrite ``rec['scores']`` for every decision row using ``MacroScorer``."""
    import torch
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from slay_next.models.macro_scorer import MacroScorer
    from slay_next.models.deck_stats import compute_deck_macro_stats, compute_deck_role_saturation
    from slay_next.training.train_coevolution import (
        card_idx, OBS_CARD_CAP, RELIC_BASE, BASE_OBS_DIM, STATS_DIM, KEY_DIM,
        ROLE_DIM, OBS_DIM, DESC_DIM, OFF_DTYPE, DT_CARD, OFF_CARD, OFF_CARD_UPG, OFF_PASS,
    )

    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = ck["ema"] if "ema" in ck else ck.get("net", ck)
    # Detect architecture dimensions cleanly from checkpoint tensors.
    if "deck_embed.slot" in sd:
        n_slots = int(sd["deck_embed.slot"].shape[0])
        desc_dim = int(sd["cand_embed.0.weight"].shape[1]) if "cand_embed.0.weight" in sd else DESC_DIM
        obs_dim = OBS_DIM if n_slots == 280 else 423
    else:
        total_in = int(sd["net.0.weight"].shape[1]) if "net.0.weight" in sd else (OBS_DIM + DESC_DIM)
        obs_dim, desc_dim = (491, 369) if total_in == 860 else (423, 368)

    net = MacroScorer(obs_dim=obs_dim, desc_dim=desc_dim)
    net.load_state_dict(sd, strict=False)
    net.eval()

    cap = OBS_CARD_CAP if obs_dim >= 491 else 110
    relic_base = RELIC_BASE if obs_dim >= 491 else 234
    base_dim = BASE_OBS_DIM if obs_dim >= 491 else 412

    def _build_obs(rec):
        raw_obs = rec.get("obs")
        deck = [str(c) for c in (rec.get("deck") or [])]
        if isinstance(raw_obs, list) and len(raw_obs) == obs_dim:
            return list(raw_obs)
        o = [0.0] * obs_dim
        if isinstance(raw_obs, list) and len(raw_obs) >= 14:
            o[:14] = [float(x) for x in raw_obs[:14]]
        else:
            act_est = 1 if len(deck) < 14 else (2 if len(deck) < 22 else 3)
            o[0] = 0.75
            o[1] = 0.80
            o[2] = 0.08
            o[3] = min(1.0, (4.0 + len(deck)) / 50.0)
            # Match obs_vec boss one-hot [4..13] rather than putting act scalars in boss slots
            o[4 + (0 if act_est == 1 else (3 if act_est == 2 else 6))] = 1.0
            o[base_dim - 4] = min(1.0, act_est / 4.0)
        for cname in deck:
            upg = cname.endswith("+") or cname.endswith("+1")
            ci = card_idx(cname)
            if 0 <= ci < cap:
                slot = ci * 2 + (1 if upg else 0)
                o[14 + slot] = min(1.0, o[14 + slot] + 1.0 / 7.0)
        if isinstance(raw_obs, list) and len(raw_obs) >= 423 and obs_dim >= 491:
            o[relic_base:base_dim] = [float(x) for x in raw_obs[234:412]]
            o[480:483] = [float(x) for x in raw_obs[420:423]]
        st = compute_deck_macro_stats(deck)
        o[base_dim:base_dim + STATS_DIM] = st[:STATS_DIM]
        if obs_dim >= 491:
            roles = compute_deck_role_saturation(deck)
            o[483:491] = roles[:ROLE_DIM]
        return o

    def _build_desc(cname):
        d = [0.0] * desc_dim
        d[OFF_DTYPE + DT_CARD] = 1.0
        s = str(cname)
        if s.upper() in ("SKIP", "PASS"):
            d[OFF_PASS] = 1.0
            return d
        ci = card_idx(s)
        d[OFF_CARD + ci] = 1.0
        if ("+" in s) and desc_dim >= 369:
            d[OFF_CARD_UPG] = 1.0
        return d

    with torch.no_grad():
        for rec in rows:
            cands = [str(c) for c in (rec.get("cands") or [])]
            if not cands:
                continue
            obs_t = torch.tensor(_build_obs(rec), dtype=torch.float32)
            descs = [_build_desc(c) for c in cands]
            # Append SKIP if policy record originally omitted SKIP or keep exact cands length
            sc = net.score(obs_t, descs).detach().cpu().numpy().tolist()
            rec["scores"] = [float(x) for x in sc]


def rank_check_labels(labels_path, checkpoint_path=""):
    """Score a checkpoint directly against precomputed teacher labels JSONL."""
    rows = []
    with open(labels_path, "r", encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    if checkpoint_path:
        _score_decisions_with_checkpoint(rows, checkpoint_path)
    taus, top1, n = [], 0, 0
    for rec in rows:
        cands = [str(c) for c in (rec.get("cands") or [])]
        scores = rec.get("scores") or rec.get("policy_scores") or []
        ev = rec.get("engine_values") or {}
        idx = [i for i, c in enumerate(cands) if c in ev and i < len(scores)]
        if len(idx) < 2:
            continue
        sc = [float(scores[i]) for i in idx]
        vals = [float(ev[cands[i]]) for i in idx]
        tau = kendall_tau(sc, vals)
        if tau is not None:
            taus.append(tau)
        best = max(range(len(vals)), key=lambda k: vals[k])
        n += 1
        if sc[best] == max(sc):
            top1 += 1
    if not taus:
        print("[RANK] no label decisions could be scored")
        return {"n": 0, "mean_tau": 0.0, "top1": 0.0}
    taus.sort()
    mean_tau = sum(taus) / len(taus)
    med_tau = taus[len(taus) // 2]
    top1_pct = 100.0 * top1 / max(n, 1)
    print("[RANK] decisions that could be scored: %d" % len(taus))
    print("[RANK] Kendall tau vs engine value: mean %+.3f median %+.3f (+ = agrees)" % (mean_tau, med_tau))
    print("[RANK] top-1 agreement: %d/%d = %.1f%%" % (top1, n, top1_pct))
    return {"n": len(taus), "mean_tau": mean_tau, "median_tau": med_tau, "top1": top1 / max(n, 1)}


def main():
    global DECKS
    ap = argparse.ArgumentParser(description="Price cards in the engine and check the policy")
    ap.add_argument("--dump", default="", help="JSONL from STS_DUMP_CARDREW")
    ap.add_argument("--eval-labels", default="", help="Precomputed teacher labels JSONL (instant --rank-check without Cargo)")
    ap.add_argument("--checkpoint", default="", help="Score decisions with this MacroScorer checkpoint before rank_check")
    ap.add_argument("--decks", type=int, default=6, help="how many distinct decks to price")
    ap.add_argument("--games", type=int, default=300, help="playouts per row (paired by seed)")
    ap.add_argument("--fights", default=";".join(DEFAULT_FIGHTS),
                    help="semicolon-separated fight ladders; each deck picks the one nearest --target-win")
    ap.add_argument("--target-win", type=float, default=0.5)
    ap.add_argument("--seed-base", type=int, default=0,
                    help="shift every playout seed; a second run on a disjoint seed range is how the pricing gets checked for reliability")
    ap.add_argument("--calib-games", type=int, default=20)
    ap.add_argument("--spec-out", default=str(ROOT / "scratch" / "card_probe_spec.json"))
    ap.add_argument("--json-out", default=str(ROOT / "scratch" / "card_probe_values.json"))
    ap.add_argument("--rank-check", action="store_true")
    ap.add_argument("--labels-out", default="",
                    help="write per-decision teacher labels as JSONL: engine values per card, the engine best card, and what the policy chose. This is the file a card-reward distillation would train on")
    args = ap.parse_args()

    if args.eval_labels and not args.dump:
        rank_check_labels(args.eval_labels, checkpoint_path=args.checkpoint)
        return
    if not args.dump:
        ap.error("--dump is required unless --eval-labels is supplied")

    rows = load_decisions(args.dump)
    if not rows:
        raise SystemExit("[CARDV][ABORT] no usable decisions in %s" % args.dump)
    DECKS = pick_decks(rows, args.decks)
    if args.checkpoint:
        _score_decisions_with_checkpoint([d["decision"] for d in DECKS], args.checkpoint)
    fights = [[m.strip() for m in f.split(",") if m.strip()]
              for f in args.fights.split(";") if f.strip()]
    print("[CARDV] %d decisions, pricing %d decks x 3 offered cards x %d playouts"
          % (len(rows), len(DECKS), args.games))
    print("[CARDV] score = 100 per win + HP kept; delta is paired per seed")
    spec = build_spec(DECKS, fights, args.games, args.calib_games, args.target_win, args.seed_base)
    probe, fight_of = run_probe(spec, pathlib.Path(args.spec_out))
    # The deck -> label map is written with the values because a value row says
    # "d07", and joining those prices back to the decisions that produced them
    # (obs, candidate lists) is impossible without it.
    deck_map = {d["label"]: list(d["cards"]) for d in DECKS}
    pathlib.Path(args.json_out).write_text(
        json.dumps({"values": probe, "fights": fight_of, "decks": deck_map}, indent=1),
        encoding="utf-8")

    for deck in DECKS:
        info = fight_of.get(deck["label"], {})
        print("[CARDV] %s  deck %2d cards  fight %-28s base win %.0f%%"
              % (deck["label"], len(deck["cards"]), info.get("fight", "?"),
                 info.get("base_win", -1)))

    agg = collections.defaultdict(list)
    ses = collections.defaultdict(list)
    for r in probe:
        if r["candidate"] != "BASE":
            agg[r["candidate"]].append(r["delta"])
            ses[r["candidate"]].append(r["se"])
    print("[CARDV] %-18s %10s %8s %5s" % ("card", "mean d", "SE", "n"))
    for cand, ds in sorted(agg.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        print("[CARDV] %-18s %+10.1f %8.1f %5d"
              % (cand, sum(ds) / len(ds), sum(ses[cand]) / len(ses[cand]), len(ds)))
    if args.rank_check:
        rank_check(probe, labels_path=(args.labels_out or None))


if __name__ == "__main__":
    main()