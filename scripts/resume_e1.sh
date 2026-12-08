#!/usr/bin/env bash
# E1 resume: only the steps that are still missing. Idempotent: an existing
# checkpoint or eval dump makes the step a no-op, so this can be rerun after
# any interruption (DSH restart, power blip, kill).
set -u
cd /c/made_in_AI/slay || exit 1
PY=.venv/Scripts/python.exe
PANEL=data/eval_seeds_600b.json
LOG=scratch/chain_e1.log

say() { echo "[E1] $*" | tee -a "$LOG"; }

evalarm() {
  local tag="$1"
  if [ -f "scratch/evalb_$tag.json" ]; then say "eval $tag already done, skip"; return 0; fi
  say "=== eval $tag start $(date +%H:%M:%S) ==="
  $PY tools/eval_sim_search.py --games 600 --mode search --search-prior on --workers 12 \
    --seeds-file "$PANEL" --dump "scratch/evalb_$tag.json" \
    --macro-path "scratch/$tag/latest_macro.pt" --battle-path "scratch/$tag/latest_battle.pt" \
    > "scratch/evalb_$tag.log" 2>&1
  say "eval $tag rc=$? $(grep -m1 -E "^Average Floor" "scratch/evalb_$tag.log")"
}

trainarm() {
  local tag="$1"; local sims="$2"
  if [ -f "scratch/$tag/latest_macro.pt" ]; then say "train $tag already done, skip"; return 0; fi
  say "=== train $tag (mcts-sims $sims) start $(date +%H:%M:%S) ==="
  $PY -m slay_next.training.train_coevolution \
    --games 5000 --batch 64 --workers 48 --mcts-sims "$sims" \
    --scaffold-keys 0 --reset-campfire-action-bias "" \
    --macro-hp-mode delta --macro-heart-potential 0 --macro-is-ratio --macro-epochs 4 \
    --macro-campfire-gauge-coef 0 --macro-card-gauge-coef 0 --champion-loadout relics \
    --eval-every 100000 --ckpt-every 500 --no-export \
    --ckpt-dir "scratch/$tag" \
    --load-macro checkpoints/coevolution/best_macro.pt \
    --load-battle checkpoints/coevolution/best_battle.pt \
    > "scratch/$tag.log" 2>&1
  say "$tag rc=$? $(grep -c "^\[STEP" "scratch/$tag.log") steps"
}

say "resume start $(date +%H:%M:%S) pid=$$"
trainarm e1_sims20 20 && evalarm e1_sims20
trainarm e1_sims80 80 && evalarm e1_sims80
say "all done $(date +%H:%M:%S)"