"""Emit data/card_price_table.json: one learned price per card.

Why this exists (2026-11-01, open-work memo section 8.1 T9): the card channel of
the macro network is weak (top-1 48.5% vs the engine pricing 400 decisions, random
33.3%), and an offline ridge on ONE scalar per card reaches held-out top-1 56.5%
(scratch/card_teacher_probe.py model A). So the missing ingredient is direct
supervision, not capacity. This script turns that teacher into a data file so an
eval arm can ask a separate question: is the teacher right about FLOORS?

Labels: data/card_labels/card_labels_s{0,1}.jsonl, each row {deck, cands,
engine_values}, two independent engine-pricing passes over the same 400 decisions
(collected with tools/probe_card_value.py; the split-half tau is +0.682, so the
average of the two passes is the better target). We fit
    engine_value(card) ~ w[card] + bias
on ALL rows, since the table is a distillation target, not a predictor being judged.
The held-out 56.5% came from the even/odd split in scratch/card_teacher_probe.py and
is NOT what this fit reports; do not read in-sample fit as a generalisation claim.
"""
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = os.path.join(ROOT, "data", "card_labels")


def load(p):
    rows = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main():
    s0 = load(os.path.join(LABELS, "card_labels_s0.jsonl"))
    s1 = load(os.path.join(LABELS, "card_labels_s1.jsonl"))
    assert len(s0) == len(s1), (len(s0), len(s1))
    names = set()
    for r in s0:
        names.update(r["deck"])
        names.update(r["cands"])
    vocab = {n: i for i, n in enumerate(sorted(names))}
    V = len(vocab)
    X = np.zeros((len(s0), V))
    y = np.zeros(len(s0))
    used = 0
    for i in range(len(s0)):
        vals = []
        for r in (s0[i], s1[i]):
            ev = r.get("engine_values") or {}
            for name, v in ev.items():
                if name in vocab:
                    X[i, vocab[name]] += 1.0
                    vals.append(float(v))
        if not vals:
            continue
        y[i] = float(np.mean(vals))
        used += 1
    keep = np.array([np.any(X[i] > 0) for i in range(len(y))])
    Xk, yk = X[keep], y[keep]
    bias = yk.mean()
    A = Xk.T @ Xk + 1.0 * np.eye(V)
    b = Xk.T @ (yk - bias)
    w = np.linalg.solve(A, b)
    pred = Xk @ w + bias
    ss_res = float(((yk - pred) ** 2).sum())
    ss_tot = float(((yk - yk.mean()) ** 2).sum())
    table = {n: round(float(w[i] + bias), 6) for n, i in vocab.items()}
    out = {
        "meta": {
            "source": "data/card_labels/card_labels_s0.jsonl + s1.jsonl (400 decisions, 2 passes, averaged)",
            "fit": "ridge one-hot per card, lambda 1.0, all rows, target = mean of the two passes",
            "r2_in_sample": round(1.0 - ss_res / max(ss_tot, 1e-9), 4),
            "rows_used": int(used),
            "cards": V,
            "note": "distillation target for CARD_REWARD; a price, not a pick policy",
        },
        "price": table,
    }
    dst = os.path.join(ROOT, "data", "card_price_table.json")
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    ranked = sorted(table.items(), key=lambda kv: -kv[1])
    print(f"[CARD-PRICE] wrote {dst}: {V} cards from {used} decisions, in-sample R2 {out['meta']['r2_in_sample']}")
    print("[CARD-PRICE] top 10:", ", ".join(f"{n}={v:+.2f}" for n, v in ranked[:10]))
    print("[CARD-PRICE] bottom 5:", ", ".join(f"{n}={v:+.2f}" for n, v in ranked[-5:]))


if __name__ == "__main__":
    main()