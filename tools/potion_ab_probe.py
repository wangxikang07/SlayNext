"""A/B probe: does the deployed policy even KNOW how to use potions?

Takes every dumped real decision state that legally offers a potion action,
and evaluates the policy three ways:
  A. as-is            (real obs)
  B. slots zeroed     (real obs with dims 19..21 forced to 0)
  C. slots forced to Block Potion value (0.20) — the 'would you use it if
     you clearly saw a defensive potion?' counterfactual

If the model's potion-vs-EndTurn preference does not move between A/B/C,
the policy simply never learned potion use (under-exposure in training),
not a perception problem. If C flips it toward potions while B suppresses
them, the obs channel works and the problem is elsewhere.
"""
import glob
import json
import os

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INST = os.path.join(ROOT, "_sts_instances")
ONNX = os.path.join(ROOT, "mod", "ai_model.onnx")
END_TURN = 75
BLOCK_POTION_VAL = 0.20

sess = ort.InferenceSession(ONNX)
IN = sess.get_inputs()[0].name

recs = []
for path in sorted(glob.glob(os.path.join(INST, "p*", "obsdump.jsonl"))):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
print(f"[LOAD] {len(recs)} records", flush=True)

sel = [r for r in recs if any(m > 0.5 for m in r["mask"][50:min(len(r["mask"]), 75)])]
print(f"[SEL] {len(sel)} states with a legal potion action", flush=True)

obs = np.stack([np.asarray(r["obs"], dtype=np.float32) for r in sel])
masks = np.stack([np.asarray(r["mask"], dtype=np.float32) for r in sel])

variants = {}
variants["A_real"] = obs.copy()
b = obs.copy(); b[:, 19:22] = 0.0
variants["B_slots_zeroed"] = b
c = obs.copy(); c[:, 19:22] = 0.0
# Put a Block Potion into the first slot that the mask says is legal.
for i, r in enumerate(sel):
    for a in range(50, min(len(r["mask"]), 75)):
        if r["mask"][a] > 0.5:
            slot = (a - 50) // 5
            c[i, 19 + slot] = BLOCK_POTION_VAL
            break
variants["C_block_potion_forced"] = c

print(f"\n{'variant':24s} {'ET-wins':>8s} {'pot-wins':>9s} {'mean(pot-ET)':>13s} {'ET>pot frac':>11s}", flush=True)
for name, mat in variants.items():
    logits = sess.run(["logits"], {IN: mat})[0]
    et_wins = pot_wins = 0
    margins = []
    for i in range(len(sel)):
        pot_idx = [a for a in range(50, min(len(masks[i]), 75)) if masks[i][a] > 0.5]
        best_pot = max(logits[i][a] for a in pot_idx)
        et = logits[i][END_TURN]
        margins.append(best_pot - et)
        if et > best_pot:
            et_wins += 1
        else:
            pot_wins += 1
    print(f"{name:24s} {et_wins:8d} {pot_wins:9d} {np.mean(margins):13.3f} "
          f"{et_wins / len(sel):11.1%}", flush=True)

# Also: how many as-is steps has the model already END-TURNED over a potion in
# the dump (chosen==65 while a potion was legal)?
held_chosen_et = sum(1 for r in sel if r["chosen"] in (END_TURN, 65))
print(f"\n[DUMP] legal-potion states where the driver actually End-Turned: "
      f"{held_chosen_et}/{len(sel)} ({held_chosen_et / len(sel):.1%})", flush=True)
