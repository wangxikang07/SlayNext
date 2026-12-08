"""Fixed battle benchmark suite (AlphaStS-inspired, Aug 2026).

Deterministic combat skill measurement: fixed deck/enemy/seed battles played by
the model's GREEDY policy, N repeats each. Fast (~2 min), low-variance, and
directly measures the diagnosed weakness (defense / boss fights) without the
noise of full-run evaluation.

Usage:
    python slay_next/training/battle_benchmark.py [ckpt_path] [repeats]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import sts_rust_engine
from models.entity_transformer import EntityTransformer

# ----------------------------------------------------------------------
# Fixed decks (card names follow RustBattleEnv conventions)
# ----------------------------------------------------------------------
STARTER_PLUS = (
    ["Strike_R"] * 4 + ["Defend_R"] * 4
    + ["Bash", "Cleave", "Pommel Strike", "Uppercut", "Shrug It Off", "Flex"]
)
MID_DECK = (
    ["Strike_R"] * 2 + ["Defend_R"] * 2
    + ["Bash+", "Cleave+", "Uppercut+", "Shrug It Off+", "Flame Barrier",
       "Inflame", "Pummel", "Carnage", "Battle Trance", "Feel No Pain"]
)
STRONG_DECK = (
    ["Strike_R", "Defend_R"]
    + ["Bash+", "Uppercut+", "Shrug It Off+", "Flame Barrier+", "Inflame",
       "Demon Form", "Impervious", "Offering", "Carnage+", "Whirlwind",
       "Feel No Pain", "Second Wind", "Battle Trance", "Limit Break"]
)

# ----------------------------------------------------------------------
# Fixed battles: (label, monsters, deck, relics, hp_scale)
# Act-1 bosses + elites first (the diagnosed wall), then Act-2 checks.
# ----------------------------------------------------------------------
BATTLES = [
    ("A1-Boss Hexaghost",   ["Hexaghost"], STARTER_PLUS, ["Burning Blood"], 1.0),
    ("A1-Boss Guardian",    ["TheGuardian"], STARTER_PLUS, ["Burning Blood"], 1.0),
    ("A1-Boss SlimeBoss",   ["SlimeBoss"], STARTER_PLUS, ["Burning Blood"], 1.0),
    ("A1-Elite GremlinNob", ["GremlinNob"], STARTER_PLUS, ["Burning Blood"], 1.0),
    ("A1-Elite Lagavulin",  ["Lagavulin"], STARTER_PLUS, ["Burning Blood"], 1.0),
    ("A1-Elite 3xSentry",   ["Sentry_Left", "Sentry_Mid", "Sentry_Right"], STARTER_PLUS, ["Burning Blood"], 1.0),
    ("A2-Boss Champ",       ["Champ"], MID_DECK, ["Burning Blood", "Vajra"], 1.0),
    ("A2-Elite BookOfStab", ["BookOfStabbing"], MID_DECK, ["Burning Blood", "Vajra"], 1.0),
    ("A2-Boss Collector",   ["TheCollector", "TorchHead", "TorchHead"], STRONG_DECK, ["Burning Blood", "Vajra", "Anchor"], 1.0),
    ("A2-Boss BronzeAuto",  ["BronzeAutomaton"], STRONG_DECK, ["Burning Blood", "Vajra", "Anchor"], 1.0),
]


def play_battle(model, device, monsters, deck, relics, seed):
    """Greedy play of one battle. Returns (won, hp_frac, turns)."""
    env = sts_rust_engine.RustBattleEnv(deck, monsters, seed=seed, relics=relics)
    obs = np.array(env.reset(), dtype=np.float32)
    turns = 0
    while turns < 120:
        turns += 1
        valid = env.valid_actions()
        if not valid:
            break
        with torch.inference_mode():
            logits, _ = model(torch.as_tensor(obs, device=device).unsqueeze(0))
        lg = logits.squeeze(0).cpu().numpy()
        act = max(valid, key=lambda a: lg[a])
        obs, _, done, won = env.step(act)
        obs = np.array(obs, dtype=np.float32)
        if done:
            return won, env.player_hp() / 80.0, turns
    return False, env.player_hp() / 80.0, turns


def run_benchmark(model, device, repeats=8, verbose=False):
    """Run the fixed-battle benchmark on a loaded model. Returns a dict:
    overall_win (0-100), boss_win (0-100), score (overall+boss), rows (per-battle).
    Importable so the training loop can use benchmark win-rate as a win-priority
    selection signal (Doc 3: evaluate by win-rate, not floors)."""
    total_win = 0
    total_games = 0
    boss_win = 0
    boss_games = 0
    rows = []
    for label, monsters, deck, relics, hp_scale in BATTLES:
        wins = 0
        hp_sum = 0.0
        turn_sum = 0
        marks = []
        for k in range(repeats):
            won, hp_frac, turns = play_battle(model, device, monsters, deck, relics, seed=910000 + k * 137)
            wins += int(won)
            hp_sum += hp_frac
            turn_sum += turns
            marks.append("W" if won else "L")
        win_pct = wins / repeats * 100.0
        total_win += wins
        total_games += repeats
        if label.startswith("A1-Boss") or label.startswith("A2-Boss"):
            boss_win += wins
            boss_games += repeats
        rows.append((label, win_pct, hp_sum / repeats * 100.0, turn_sum / repeats, "".join(marks)))
    overall = total_win / max(1, total_games) * 100.0
    boss_pct = boss_win / max(1, boss_games) * 100.0
    return {"overall_win": overall, "boss_win": boss_pct,
            "score": overall + boss_pct, "rows": rows}


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else r"checkpoints\slaynext_fidelity5\slaynext_best.pt"
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = EntityTransformer(obs_dim=460, action_dim=66, d_model=256, n_heads=4, n_layers=4).to(device)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck))
    missing = [k for k in sd if k not in model.state_dict()]
    model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"[BENCH] loaded {ckpt}" + (f" (extra keys ignored: {missing})" if missing else ""), flush=True)

    print(f"[BENCH] {len(BATTLES)} battles x {repeats} repeats, greedy policy, device={device}")
    print("-" * 84, flush=True)
    print(f"{'battle':24s} {'win%':>6s} {'hp%':>6s} {'turns':>6s}   per-repeat")
    print("-" * 84, flush=True)

    res = run_benchmark(model, device, repeats=repeats)
    for label, win_pct, hp_pct, turns, marks in res["rows"]:
        print(f"{label:24s} {win_pct:6.1f} {hp_pct:6.1f} {turns:6.1f}   {marks}", flush=True)

    print("-" * 84, flush=True)
    print(f"OVERALL win rate: {res['overall_win']:.1f}% | BOSS win rate: {res['boss_win']:.1f}%")
    print(f"[BENCH] SCORE = {res['score']:.2f} (overall + boss)")


if __name__ == "__main__":
    main()
