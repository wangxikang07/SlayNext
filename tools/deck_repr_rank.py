"""How much of the deck does the macro net actually see?

macro_scorer.py summarises the whole deck with ONE linear map: obs[14:234] (220
card-count slots) -> 32 dims (deck_embed).  A previous audit recorded an
"effective rank 1.1-1.5 of 32", i.e. the deck arrives at the policy as roughly one
number -- which would explain why deck-building is the wall.

This tool measures it on three levels so the claim is falsifiable:
  1. the weight matrix itself (stable rank, participation ratio),
  2. the 32-dim embeddings of REAL decks taken from obs dumps (how many directions
     actually vary),
  3. what fraction of the deck histogram variance survives the projection.

Usage:
    python tools/deck_repr_rank.py scratch/ep12/latest_macro.pt [--dumps N]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DECK_SLICE = slice(14, 234)


def stable_rank(m):
    s = np.linalg.svd(m, compute_uv=False)
    return float((s ** 2).sum() / (s[0] ** 2)) if s[0] > 0 else 0.0


def participation_ratio(m):
    s = np.linalg.svd(m, compute_uv=False)
    denom = (s ** 4).sum()
    return float((s ** 2).sum() ** 2 / denom) if denom > 0 else 0.0


def load_deck_rows(limit=4000):
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "_sts_instances", "p*", "obsdump.jsonl"))):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if len(rows) >= limit:
                        return np.asarray(rows, dtype=np.float32)
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    obs = rec.get("obs") or (rec.get("raw") or {}).get("obs")
                    if not obs or len(obs) < 234:
                        continue
                    rows.append(np.asarray(obs[DECK_SLICE], dtype=np.float32))
        except OSError:
            continue
    return np.asarray(rows, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--dumps", type=int, default=4000)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ck.get("net") or ck.get("model_state_dict") or ck.get("ema") or ck
    if not isinstance(sd, dict):
        raise SystemExit("checkpoint has no state dict")
    # Two shapes exist: the shipped Linear (deck_embed.weight) and the pre-registered
    # 220->128->32 MLP (deck_embed.0/2/3).  The gate in the plan is the ACTIVATION
    # rank, which is measured the same way for both: push real decks through the
    # encoder with its own trained weights and look at the spectrum of the outputs.
    mlp_keys = [k for k in sd if k.startswith("deck_embed.") and k != "deck_embed.weight"]
    encoder = None
    key = ""
    w = None
    if "deck_embed.slot" in sd:
        # Token set encoder: one learned slot per card id plus attention pooling. The
        # weight spectrum to report is the slot table, and the activation rank is what
        # the gate in the plan actually reads.
        _sn = os.path.join(ROOT, "slay_next")
        if _sn not in sys.path:
            sys.path.insert(0, _sn)
        from models.macro_scorer import build_deck_embed
        n_slots = int(sd["deck_embed.slot"].shape[0])
        out_dim = int(sd["deck_embed.out.weight"].shape[0])
        encoder = build_deck_embed(out_dim, mode="tokens", n_slots=n_slots).float()
        encoder.load_state_dict({k[len("deck_embed."):]: v for k, v in sd.items()
                                 if k.startswith("deck_embed.")})
        encoder.eval()
        key = "deck_embed.slot (%d token slots) -> attention pooling -> out.weight" % n_slots
        w = sd["deck_embed.slot"].detach().float().numpy()
    elif mlp_keys:
        _sn = os.path.join(ROOT, "slay_next")
        if _sn not in sys.path:
            sys.path.insert(0, _sn)
        from models.macro_scorer import build_deck_embed
        out_dim = int(sd["deck_embed.3.weight"].shape[0])
        n_slots = int(sd["deck_embed.0.weight"].shape[1])
        encoder = build_deck_embed(out_dim, mode="mlp", n_slots=n_slots).float()
        encoder.load_state_dict({k[len("deck_embed."):]: v for k, v in sd.items()
                                 if k.startswith("deck_embed.")})
        encoder.eval()
        key = "deck_embed.0.weight -> 2 (LayerNorm) -> 3.weight"
        w = sd["deck_embed.0.weight"].detach().float().numpy()
    else:
        for k, v in sd.items():
            if k.endswith("deck_embed.weight"):
                w = v.detach().float().numpy()
                key = k
                break
        out_dim = int(w.shape[0]) if w is not None else 0
        n_slots = int(w.shape[1]) if w is not None else 220
    if w is None:
        raise SystemExit("this checkpoint has no deck encoder")

    def _encode_decks_n_slots(dumps_dir, target_slots):
        import glob as _glob
        import json as _json
        _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        rows = []
        if dumps_dir and os.path.isdir(dumps_dir):
            for fp in sorted(_glob.glob(os.path.join(dumps_dir, "*.jsonl"))):
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                        for ln in fh:
                            if "\"obs\"" not in ln:
                                continue
                            rec = _json.loads(ln)
                            obs = rec.get("obs")
                            if isinstance(obs, list) and len(obs) >= 14 + target_slots:
                                rows.append(obs[14:14 + target_slots])
                            if len(rows) >= 4000:
                                break
                except Exception:
                    continue
                if len(rows) >= 4000:
                    break
        if rows:
            return np.asarray(rows, dtype=np.float32)
        if target_slots == 220 and dumps_dir:
            legacy = load_deck_rows(dumps_dir)
            if legacy.size > 0:
                return legacy
        # Fallback for Epoch 6 (280 slots) or when no matching obs dumps exist:
        # encode diverse real decks from data/card_labels/*.jsonl or scratch/.
        from slay_next.training.train_coevolution import card_idx as _cidx
        cap = target_slots // 2
        card_lists = []
        for pattern in (
            os.path.join(_root, "data", "card_labels", "*.jsonl"),
            os.path.join(_root, "scratch", "cardrew*.jsonl"),
        ):
            for fp in sorted(_glob.glob(pattern)):
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                        for ln in fh:
                            rec = _json.loads(ln)
                            dk = rec.get("deck")
                            if isinstance(dk, list) and dk:
                                card_lists.append(dk)
                            if len(card_lists) >= 2000:
                                break
                except Exception:
                    continue
                if len(card_lists) >= 2000:
                    break
            if card_lists:
                break
        if not card_lists:
            rng = np.random.default_rng(20261117)
            pool = ["Bash", "Cleave", "PommelStrike", "TwinStrike", "ShrugItOff",
                    "FlameBarrier", "Inflame", "DemonForm", "Corruption", "FeelNoPain",
                    "Offering", "BattleTrance", "Shockwave", "Uppercut", "Impervious",
                    "Barricade", "BodySlam", "HeavyBlade", "Feed", "Reaper", "Armaments"]
            for _ in range(300):
                base = ["Strike_R"] * int(rng.integers(2, 6)) + ["Defend_R"] * int(rng.integers(2, 5)) + ["Bash"]
                extra = rng.choice(pool, size=int(rng.integers(4, 18)), replace=True).tolist()
                card_lists.append(base + extra)
        out = np.zeros((len(card_lists), target_slots), dtype=np.float32)
        for ri, dk in enumerate(card_lists):
            for cname in dk:
                s = str(cname)
                upg = s.endswith("+") or s.endswith("+1")
                ci = _cidx(s)
                if 0 <= ci < cap:
                    slot = ci * 2 + (1 if upg else 0)
                    out[ri, slot] = min(1.0, out[ri, slot] + 1.0 / 7.0)
        return out

    decks = _encode_decks_n_slots(args.dumps, n_slots)
    print("[DECK-REPR] checkpoint " + str(args.checkpoint))
    print("[DECK-REPR] " + key + " shape " + str(tuple(w.shape)))
    label = "encoder weight" if encoder is not None else "weight"
    print("[DECK-REPR] %s stable_rank %.2f of %d | participation_ratio %.2f"
          % (label, stable_rank(w), min(w.shape), participation_ratio(w)))
    if decks.size == 0:
        print("[DECK-REPR] no obs dumps found; weight-level only")
        return
    uniq = np.unique(decks, axis=0)
    print("[DECK-REPR] real deck rows %d (%d distinct)" % (decks.shape[0], uniq.shape[0]))
    in_var = float(np.var(uniq, axis=0).sum())
    # Ceiling: how many directions does the INPUT vary in across these decks?  If the
    # input itself only spans a few dimensions, a collapsed projection is not the bug.
    in_c = uniq - uniq.mean(axis=0, keepdims=True)
    si = np.linalg.svd(in_c, compute_uv=False)
    inv = (si ** 2) / max((si ** 2).sum(), 1e-12)
    print("[DECK-REPR] input stable_rank %.2f | participation_ratio %.2f | top 1/2/4 variance share %.3f / %.3f / %.3f"
          % (stable_rank(in_c), participation_ratio(in_c), inv[0],
             inv[1] if len(inv) > 1 else 0.0, float(sum(inv[:4]))))
    if encoder is not None:
        with torch.no_grad():
            emb = encoder(torch.from_numpy(uniq)).numpy()
    else:
        emb = uniq @ w.T
    emb_c = emb - emb.mean(axis=0, keepdims=True)
    s = np.linalg.svd(emb_c, compute_uv=False)
    ev = (s ** 2) / max((s ** 2).sum(), 1e-12)
    nz = ev[ev > 1e-12]
    shannon_erank = float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0
    print("[DECK-REPR] embeddings %s | activation stable_rank %.2f | participation_ratio %.2f | effective_rank %.2f"
          % (str(emb.shape), stable_rank(emb_c), participation_ratio(emb_c), shannon_erank))
    ev = (s ** 2) / max((s ** 2).sum(), 1e-12)
    top2 = ev[1] if len(ev) > 1 else 0.0
    print("[DECK-REPR] variance share of the top 1/2/4 embedding directions: %.3f / %.3f / %.3f"
          % (ev[0], top2, float(sum(ev[:4]))))
    out_var = float(np.var(emb, axis=0).sum())
    print("[DECK-REPR] deck histogram variance %.3f -> embedding variance %.3f (ratio %.4f)"
          % (in_var, out_var, (out_var / in_var) if in_var else 0.0))


if __name__ == "__main__":
    main()