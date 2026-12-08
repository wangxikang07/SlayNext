#!/usr/bin/env python3
"""Does the macro net's deck branch preserve the differences that matter?

The plan `docs/plans/2026-10-29-model-capacity-and-deck-representation.md` claims
that a whole 34-card deck is squeezed through `deck_embed = Linear(220, 32)`
(`slay_next/models/macro_scorer.py:348`), so (a) the deck branch has rank <= 32
with a null space of >= 188 dims, and (b) two different decks can land on the same
32-dim vector.  Both follow from linear algebra alone.  What arithmetic cannot
answer is whether the 32 surviving dims still separate *real* decks -- the count
vector is sparse (about 21 of 220 slots are non-zero for a 34-card deck), and a
random projection of a sparse vector keeps pairwise distances well.

So this probe measures it on real data, with no training and no simulator:

  * effective rank of the 150 champion decks in deck-embed space
    (participation ratio of the singular values, plus the top-4 variance share),
  * distance preservation: Spearman between pairwise L2 in 220-dim count space and
    in 32-dim embed space, and how often the nearest neighbour survives,
  * key-card sensitivity: |delta embed| when one card is added (+SneckoEye,
    +DemonForm, +Regret, ...) scaled by the median distance between two decks --
    if adding a win-rate-defining card moves a deck less than two arbitrary decks
    differ, the branch cannot represent "this is the deck that kills the heart",
  * kernel sanity: how many deck pairs are near-identical (< 1e-3) in embed space
    while differing in count space -- the "distinct decks, same vector" case.

Win rates are NOT measured here; that is J1 proper and needs the simulator.  This
probe answers the cheaper half: can the representation distinguish the inputs at
all, which is the gate for spending a day on P1.

Usage
  .venv/Scripts/python.exe tools/probe_deck_representation.py
  .venv/Scripts/python.exe tools/probe_deck_representation.py --ckpt scratch/ep9_verify/latest_macro.pt --json scratch/rep_ep9.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DECK_SLOTS = 110          # macro_scorer.py:348 -> Linear(220, 32)
COUNT_STEP = 1.0 / 7.0
COUNT_CAP = 1.0

# Cards whose presence changes the heart win rate by a measured amount
# (docs/plans/2026-10-18-act4-heart-deck-not-pilot.md): +SneckoEye took a pool of
# 0/90 decks to 2/36, +DemonForm+ appears in 4/4 winning decks.  +Clash and
# +Regret are the controls: a card that should not help, and a curse.
# NOTE: SneckoEye is a RELIC, not a card -- it cannot enter the 220-slot count vector
# at all (it lives in obs[234:412]).  That is itself a finding: the +2-draw relic that
# took 0/90 decks to 2/36 is invisible to the deck branch, it only shows up through
# relic_embed.  Keep only real cards here, and keep Regret so the >=110 drop is visible.
SWAP_CARDS = ["DemonForm", "Reaper", "Impervious", "Clash", "Regret"]


# --------------------------------------------------------------------------- #
# pure-numeric core (imported by tests, no torch)
# --------------------------------------------------------------------------- #
def deck_count_vector(cards, slot_of, norm_key, n_slots: int = DECK_SLOTS) -> list[float]:
    """2*n_slots count vector with the trainer's mapping (220 legacy, 280 Epoch 6)."""
    o = [0.0] * (n_slots * 2)
    for raw in cards:
        name = str(raw)
        upgraded = "+" in name
        base = name.split("+")[0].strip()
        slot = slot_of.get(norm_key(base))
        if slot is None or not (0 <= slot < n_slots):
            continue
        idx = slot * 2 + (1 if upgraded else 0)
        o[idx] = min(COUNT_CAP, o[idx] + COUNT_STEP)
    return o


def matmul_vec(vec, weight):
    """Row vector times W^T for W of shape (out, in), mirroring nn.Linear(bias=False)."""
    res = [0.0] * len(weight)
    for j, row in enumerate(weight):
        acc = 0.0
        for i, w in enumerate(row):
            if w:
                acc += w * vec[i]
        res[j] = acc
    return res


def l2(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def participation_ratio(singular_values) -> float:
    """(sum s^2)^2 / sum s^4: 1 for a rank-1 cloud, d for an isotropic one."""
    sq = [s * s for s in singular_values]
    denom = sum(s * s for s in sq)
    if denom <= 0:
        return 0.0
    return (sum(sq) ** 2) / denom


def spearman(xs, ys) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if vx == 0 or vy == 0:
        return float("nan")
    return cov / (vx * vy)


def singular_values(matrix) -> list:
    import numpy as np

    if not matrix or not matrix[0]:
        return []
    a = np.asarray(matrix, dtype=np.float64)
    if not a.any():
        return [0.0] * min(a.shape)
    return [float(x) for x in np.linalg.svd(a, compute_uv=False)]


def _embed_counts(counts, weight, encode_fn=None):
    if encode_fn is not None:
        return encode_fn(counts)
    return [matmul_vec(v, weight) for v in counts]


def analyse(counts, weight, encode_fn=None) -> dict:
    """Representation statistics for count vectors under linear or nonlinear deck_embed.

    The spectrum is computed on the CENTRED cloud: every real deck shares a large common
    component (5 Strikes, 4-5 Defends, ...), so an uncentred PCA reports "rank 1" for any
    representation whatsoever and would be a fake finding.
    """
    embeds = _embed_counts(counts, weight, encode_fn=encode_fn)
    n = len(counts)
    used = [sum(1 for x in v if x > 0) for v in counts]

    dim = len(embeds[0]) if embeds else 0
    mean_e = [sum(e[k] for e in embeds) / n for k in range(dim)] if n else []
    centred = [[e[k] - mean_e[k] for k in range(dim)] for e in embeds]
    mean_norm = math.sqrt(sum(x * x for x in mean_e))
    spread = statistics.mean(l2(e, mean_e) for e in embeds) if n else float("nan")

    # The input cloud, so "rank 1.5" can be read as distortion rather than as a property
    # of the population: every deck shares Strike/Defend, so the counts are low-rank too.
    mean_c = [sum(v[k] for v in counts) / n for k in range(len(counts[0]))] if n else []
    centred_counts = [[x - mean_c[k] for k, x in enumerate(v)] for v in counts]
    c_sv = singular_values(centred_counts)

    w_sv = singular_values(weight)
    e_sv = singular_values(centred)
    total_var = sum(s * s for s in e_sv)
    top4 = (sum(s * s for s in e_sv[:4]) / total_var) if total_var > 0 else float("nan")
    raw_sv = singular_values(embeds)
    raw_var = sum(s * s for s in raw_sv)
    top4_raw = (sum(s * s for s in raw_sv[:4]) / raw_var) if raw_var > 0 else float("nan")

    raw_d, emb_d = [], []
    nn_ok = 0
    nn_total = 0
    near_dup = 0
    for i in range(n):
        best_raw = (float("inf"), -1)
        best_emb = (float("inf"), -1)
        for j in range(n):
            if i == j:
                continue
            dr = l2(counts[i], counts[j])
            de = l2(embeds[i], embeds[j])
            raw_d.append(dr)
            emb_d.append(de)
            if dr < best_raw[0]:
                best_raw = (dr, j)
            if de < best_emb[0]:
                best_emb = (de, j)
        nn_total += 1
        if best_raw[1] == best_emb[1]:
            nn_ok += 1
    for i in range(n):
        for j in range(i + 1, n):
            dr = l2(counts[i], counts[j])
            de = l2(embeds[i], embeds[j])
            if dr > 0 and de <= 1e-3 * math.sqrt(max(1, len(embeds[i]))):
                near_dup += 1

    med_emb = statistics.median(emb_d) if emb_d else float("nan")
    return {
        "decks": n,
        "slots_used_mean": statistics.mean(used) if used else 0.0,
        "weight_shape": [len(weight), len(weight[0]) if weight else 0],
        "weight_singulars": w_sv,
        "weight_rank_eff": participation_ratio(w_sv),
        "embed_singulars": e_sv,
        "count_pr": participation_ratio(c_sv),
        "embed_pr": participation_ratio(e_sv),
        "embed_top4_share": top4,
        "embed_pr_uncentred": participation_ratio(raw_sv),
        "embed_top4_share_uncentred": top4_raw,
        "mean_embed_norm": mean_norm,
        "spread_embed": spread,
        "spread_over_mean": (spread / mean_norm) if mean_norm else float("nan"),
        "median_pair_distance_embed": med_emb,
        "distance_spearman": spearman(raw_d, emb_d),
        "nn_preserved": (nn_ok / nn_total) if nn_total else float("nan"),
        "near_duplicate_pairs": near_dup,
        "embed_pairs": len(emb_d),
    }


def swap_sensitivity(base_counts, variants, weight, median_pair_distance: float, encode_fn=None) -> list:
    """Median |delta embed| per +1 card, in units of the median inter-deck distance."""
    rows = []
    base_emb = _embed_counts(base_counts, weight, encode_fn=encode_fn)
    for label, var_counts in variants.items():
        var_emb = _embed_counts(var_counts, weight, encode_fn=encode_fn)
        deltas = [l2(a, b) for a, b in zip(base_emb, var_emb)]
        med = statistics.median(deltas) if deltas else float("nan")
        ratio = (med / median_pair_distance) if median_pair_distance else float("nan")
        rows.append({"card": label, "delta": med, "ratio": ratio, "n": len(deltas),
                     "representable": med > 0.0})
    return rows


# --------------------------------------------------------------------------- #
# data loading (torch only here)
# --------------------------------------------------------------------------- #
def load_weight(ckpt_path: str):
    """Load deck_embed (linear, mlp, or Epoch-6 tokens) matching checkpoint dims."""
    import torch
    from slay_next.models.macro_scorer import MacroScorer

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("net", ckpt) if isinstance(ckpt, dict) else ckpt
    if not any(k.startswith("deck_embed") for k in sd):
        raise SystemExit(f"[REP][ABORT] {ckpt_path} has no deck_embed parameters")

    in_dim = int(sd["net.0.weight"].shape[1]) if "net.0.weight" in sd else 791
    if "deck_embed.slot" in sd:
        deck_mode = "tokens"
    elif "deck_embed.0.weight" in sd:
        deck_mode = "mlp"
    else:
        deck_mode = "linear"

    inferred_embed = int(sd["cand_embed.weight"].shape[0]) if "cand_embed.weight" in sd else None
    q_t = sd.get("deck_embed.query")
    inferred_queries = (1 if q_t.dim() == 1 else int(q_t.shape[0])) if isinstance(q_t, torch.Tensor) else None
    model = MacroScorer(
        input_dim=in_dim, aux_dim=4 if in_dim >= 788 else 1, deck_mode=deck_mode,
        embed_dim=inferred_embed, deck_queries=inferred_queries,
    )
    model.eval()
    missing, unexpected = model.load_state_dict(sd, strict=False)

    if deck_mode == "tokens":
        w = model.deck_embed.out.weight.detach().tolist()
    elif deck_mode == "mlp":
        w = model.deck_embed[-1].weight.detach().tolist()
    else:
        w = model.deck_embed.weight.detach().tolist()

    def _encode_fn(vecs):
        if not vecs:
            return []
        with torch.inference_mode():
            t = torch.as_tensor(vecs, dtype=torch.float32)
            return model.deck_embed(t).detach().cpu().tolist()

    return w, {
        "ckpt": os.path.relpath(ckpt_path, ROOT).replace("\\", "/"),
        "input_dim": int(in_dim),
        "deck_mode": deck_mode,
        "deck_slots": int(model.deck_slots),
        "n_slots": int(model.deck_slots // 2),
        "encode_fn": _encode_fn,
        "missing": [k for k in missing if k.startswith("deck_embed")],
        "unexpected": [k for k in unexpected if k.startswith("deck_embed")],
        "sim_version": ckpt.get("sim_version") if isinstance(ckpt, dict) else None,
        "done": ckpt.get("done") if isinstance(ckpt, dict) else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decks", default="checkpoints/coevolution/champion_decks.json")
    ap.add_argument("--ckpt", default="checkpoints/coevolution/best_macro.pt")
    ap.add_argument("--json", default=None, help="dump the numbers here")
    ap.add_argument("--swaps", default=",".join(SWAP_CARDS))
    args = ap.parse_args()

    from slay_next.training.train_coevolution import _norm_card_key, _obs_cards_norm

    with open(os.path.join(ROOT, args.decks), encoding="utf-8") as f:
        decks = json.load(f)["champions"]
    weight, meta = load_weight(os.path.join(ROOT, args.ckpt))
    n_slots = int(meta.get("n_slots", DECK_SLOTS))
    n_count_dims = n_slots * 2
    encode_fn = meta.get("encode_fn")

    def vec(cards):
        return deck_count_vector(cards, _obs_cards_norm, _norm_card_key, n_slots=n_slots)

    counts = [vec(d) for d in decks]
    res = analyse(counts, weight, encode_fn=encode_fn)
    meta_json = {k: v for k, v in meta.items() if k != "encode_fn"}
    res["meta"] = meta_json
    res["deck_sizes"] = [len(d) for d in decks]

    variants = {}
    for name in [s.strip() for s in args.swaps.split(",") if s.strip()]:
        variants[name] = [vec(list(d) + [name]) for d in decks]
    res["swaps"] = swap_sensitivity(
        counts, variants, weight, res["median_pair_distance_embed"], encode_fn=encode_fn,
    )

    embed_dim = res["weight_shape"][0]
    print(f"[REP] ckpt {meta_json['ckpt']} ({meta_json['deck_mode']}, in={meta_json['input_dim']})  decks {res['decks']}  "
          f"cards/deck {statistics.mean(res['deck_sizes']):.1f}  "
          f"count slots used {res['slots_used_mean']:.1f} of {n_count_dims}")
    ws = res["weight_singulars"]
    print(f"[REP] deck_embed out_proj {res['weight_shape'][1]}x{embed_dim}  "
          f"sigma max {ws[0]:.3f} min {ws[-1]:.3f}  cond {ws[0] / ws[-1] if ws[-1] else float('inf'):.1f}  "
          f"effective rank {res['weight_rank_eff']:.1f}/{embed_dim}")
    print(f"[REP] input cloud (centred counts): effective rank {res['count_pr']:.1f}/{n_count_dims} "
          f"-> kept {100 * res['embed_pr'] / res['count_pr'] if res['count_pr'] else float('nan'):.0f}% of it")
    print(f"[REP] deck cloud (centred): effective rank {res['embed_pr']:.1f}/{embed_dim} "
          f"({100 * res['embed_pr'] / embed_dim:.0f}% of dims), "
          f"top-4 dims hold {100 * res['embed_top4_share']:.0f}% of variance")
    print(f"[REP] common component {res['mean_embed_norm']:.3f} vs spread {res['spread_embed']:.3f} "
          f"(spread/mean {100 * res['spread_over_mean']:.0f}%)")
    print(f"[REP] distance preservation {n_count_dims} -> {embed_dim}: "
          f"Spearman {res['distance_spearman']:.3f}  nearest neighbour kept {100 * res['nn_preserved']:.0f}%")
    print(f"[REP] median distance between two decks {res['median_pair_distance_embed']:.4f}; "
          f"near-identical embed pairs {res['near_duplicate_pairs']}/{res['embed_pairs']}")
    for row in res["swaps"]:
        note = "" if row["representable"] else f"  <-- DROPPED (slot >= {n_slots}): invisible to the net"
        print(f"[REP] +{row['card']:<12} moves the deck {row['delta']:.4f} "
              f"= {row['ratio']:.2f}x the median deck-to-deck distance{note}")

    verdict = []
    if res["embed_pr"] < 4.0:
        verdict.append("the deck cloud is effectively low-rank: different decks collide")
    if res["distance_spearman"] < 0.8:
        verdict.append("distances are badly distorted by the 32-dim bottleneck")
    key = [r for r in res["swaps"] if r["card"] in ("SneckoEye", "DemonForm")]
    ctrl = [r for r in res["swaps"] if r["card"] in ("Clash", "Regret")]
    if key and ctrl and min(r["ratio"] for r in key) <= max(r["ratio"] for r in ctrl):
        verdict.append("a win-rate card is not more visible than a junk card")
    print("[REP] VERDICT: " + ("; ".join(verdict) if verdict else
          "the 32-dim branch preserves the deck geometry on this population "
          "(capacity loss is theoretical, not measured) -- J1 must show it costs win rate"))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[REP] wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
