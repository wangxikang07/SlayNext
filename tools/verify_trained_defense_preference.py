import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slay_next"))
import json
import torch

from models.macro_scorer import MacroScorer
from models.deck_stats import compute_deck_macro_stats

def main():
    ckdir = Path("checkpoints/coevolution")
    m_ckpt = torch.load(ckdir / "best_macro.pt", map_location="cpu", weights_only=False)
    scorer = MacroScorer(input_dim=788, embed_dim=32)
    scorer.load_state_dict(m_ckpt["net"])
    scorer.eval()

    with open("slay_next/models/macro_card_vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    with open("mod/src/main/resources/macro_obs_cards.json", "r", encoding="utf-8") as f:
        obs_cards = json.load(f)

    # Starter deck
    deck = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"]
    obs = [0.0] * 420
    obs[0] = 80.0 / 200.0  # cur hp
    obs[1] = 80.0 / 200.0  # max hp
    obs[2] = 99.0 / 1800.0 # gold
    obs[3] = 1.0 / 60.0    # floor 1
    obs[4] = 1.0           # slime boss

    for c_str in deck:
        upgraded = c_str.endswith("+")
        base = c_str[:-1] if upgraded else c_str
        slot = obs_cards.get(base)
        if slot is not None and 0 <= slot < 110:
            idx = 14 + slot * 2 + (1 if upgraded else 0)
            obs[idx] = min(1.0, obs[idx] + (1.0 / 7.0))

    stats = compute_deck_macro_stats(deck)
    for i in range(min(8, len(stats))):
        obs[412 + i] = stats[i]

    cards_to_test = [
        "Defend_R", "Shrug It Off", "Armaments", "Iron Wave", "Disarm",
        "Ghostly Armor", "Impervious", "Flame Barrier", "Power Through",
        "Strike_R", "Carnage", "Anger", "Pommel Strike", "Hemokinesis",
        "Heavy Blade", "Twin Strike", "Clothesline", "Uppercut", "Feed",
        "Offering", "Battle Trance", "Spot Weakness", "Inflame"
    ]

    scores = {}
    for c in cards_to_test:
        clean = c.replace("+", "").strip()
        c_idx = vocab.get(clean, vocab.get(c, 255))
        desc = [0.0] * 368
        desc[4] = 1.0 # DT_CARD
        desc[5 + c_idx] = 1.0
        inp = torch.tensor([obs + desc], dtype=torch.float32)
        with torch.no_grad():
            sc = scorer(inp).item()
        scores[c] = sc

    # Also skip option
    desc_skip = [0.0] * 368
    desc_skip[4] = 1.0
    desc_skip[367] = 1.0 # OFF_PASS
    inp_skip = torch.tensor([obs + desc_skip], dtype=torch.float32)
    with torch.no_grad():
        skip_sc = scorer(inp_skip).item()

    cards_to_eval = ["Defend_R", "Strike_R", "Impervious", "Flame Barrier", "Power Through", "Carnage", "Anger", "Shrug It Off", "Disarm"]

    def eval_model(path, title):
        if not path.exists():
            print(f"Skipping {path}")
            return
        m_ckpt = torch.load(path, map_location="cpu", weights_only=False)
        m_scorer = MacroScorer(input_dim=788, embed_dim=32)
        m_scorer.load_state_dict(m_ckpt["net"])
        m_scorer.eval()
        print(f"\n--- {title} ({path.name}) ---")
        for c in cards_to_eval:
            c_idx = vocab.get(c.replace("+", "").strip(), 255)
            desc = [0.0] * 368
            desc[4] = 1.0
            desc[5 + c_idx] = 1.0
            with torch.no_grad():
                val = m_scorer(torch.tensor([obs + desc], dtype=torch.float32)).item()
            print(f"{c:16s}: {val:+.4f}")

    eval_model(Path("checkpoints/coevolution_30k_eval34_archive/best_macro.pt"), "Legacy Baseline (Before Defense Fix)")
    eval_model(ckdir / "best_macro.pt", "Best Macro Checkpoint (Eval 32.33)")
    eval_model(ckdir / "milestones" / "macro_game_10000.pt", "10k Game Milestone")
    eval_model(ckdir / "milestones" / "macro_game_20000.pt", "20k Game Milestone (Final)")

if __name__ == "__main__":
    main()
