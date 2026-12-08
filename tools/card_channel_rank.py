"""How many directions does a single offered card reach the macro policy through?

The deck histogram has its own channel (deck_embed) and was measured at 3.11 effective
directions. This is the other half of the same question: a card reward candidate is
encoded as a one-hot in the 368-dim descriptor, and the first layer multiplies that
block by a 128x256 matrix -- which is itself a learned embedding table, one row per
card id. If that block is low rank, then the policy cannot tell most cards apart no
matter how good the reward signal is, and no amount of extra training will fix it.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.deck_repr_rank import participation_ratio, stable_rank  # noqa: E402

OFF_CARD = 5      # dtype(5) then 256 card slots, see train_coevolution.py:283
VOCAB_CAP = 256


def offered_cards(dump_path):
    """Card names the policy was actually offered, most frequent first."""
    counts = collections.Counter()
    if not dump_path or not os.path.exists(dump_path):
        return counts
    with open(dump_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue  # torn line from a writer that is still running
            for name in rec.get("cands") or []:
                counts[str(name)] += 1
    return counts


def measure(ckpt_path, dump_path=None, top=24):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = sd.get("net") or sd.get("model_state_dict") or sd
    W = st["net.0.weight"].detach().cpu().numpy()
    block = W[:, OFF_CARD:OFF_CARD + VOCAB_CAP]      # (hidden, 256)
    rows = block.T                                   # (256 card ids, hidden)
    centered = rows - rows.mean(axis=0)
    counts = offered_cards(dump_path)
    return {
        "ckpt": os.path.basename(ckpt_path),
        "block_shape": list(block.shape),
        "weight_stable_rank": round(stable_rank(block), 3),
        "weight_pr": round(participation_ratio(block), 3),
        "centered_stable_rank": round(stable_rank(centered), 3),
        "centered_pr": round(participation_ratio(centered), 3),
        "row_norm_median": round(float(np.median(np.linalg.norm(rows, axis=1))), 4),
        "row_norm_max": round(float(np.linalg.norm(rows, axis=1).max()), 4),
        "offered_cards": counts.most_common(top),
    }


def _fmt(res):
    print("[CARD-CHANNEL] %s: first-layer card block %s" % (res["ckpt"], res["block_shape"]))
    print("[CARD-CHANNEL] stable rank (weight) %.3f of %d, participation ratio %.2f"
          % (res["weight_stable_rank"], min(res["block_shape"]), res["weight_pr"]))
    print("[CARD-CHANNEL] stable rank (centered rows) %.3f, PR %.2f"
          % (res["centered_stable_rank"], res["centered_pr"]))
    print("[CARD-CHANNEL] row norms median %.4f max %.4f"
          % (res["row_norm_median"], res["row_norm_max"]))
    if res["offered_cards"]:
        print("[CARD-CHANNEL] cards the policy was actually offered: %s"
              % ", ".join("%s x%d" % (n, c) for n, c in res["offered_cards"]))


def main():
    ap = argparse.ArgumentParser(description="Effective rank of the per-card embedding block")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dump", default="", help="STS_DUMP_CARDREW jsonl (what was offered)")
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    res = measure(args.ckpt, args.dump or None, args.top)
    _fmt(res)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()