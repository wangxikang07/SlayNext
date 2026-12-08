from pathlib import Path
import torch
import pytest
from slay_next.models.macro_scorer import MacroScorer
from slay_next.training.train_coevolution import card_idx, _blank, OFF_DTYPE, DT_CARD, OFF_CARD, OFF_PASS

def test_defensive_scaling_cards_viable_vs_skip():
    ckpt_path = Path("checkpoints/coevolution/best_macro.pt")
    if not ckpt_path.exists():
        pytest.skip("legacy checkpoints/coevolution/best_macro.pt removed during Epoch 1-7 cleanup")
    ck = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    sd = ck['ema'] if 'ema' in ck else ck['net']
    net = MacroScorer(obs_dim=420, desc_dim=368)
    net.load_state_dict(sd)
    net.eval()

    # State: Floor 20, 50/80 HP
    o = [0.0] * 420
    o[0] = 50 / 200.0
    o[1] = 80 / 200.0
    o[3] = 20 / 60.0

    d_skip = _blank()[:368]
    d_skip[OFF_DTYPE + DT_CARD] = 1.0
    d_skip[OFF_PASS] = 1.0

    with torch.no_grad():
        skip_score = net.score(torch.tensor(o, dtype=torch.float32), [d_skip]).item()

    for c in ["ShrugItOff", "FeelNoPain", "TrueGrit", "PowerThrough", "Barricade", "Impervious"]:
        d = _blank()[:368]
        d[OFF_DTYPE + DT_CARD] = 1.0
        d[OFF_CARD + card_idx(c)] = 1.0
        with torch.no_grad():
            s = net.score(torch.tensor(o, dtype=torch.float32), [d]).item()
        assert s >= skip_score - 1.0, f"{c} score ({s:.2f}) must not collapse far below SKIP ({skip_score:.2f}, diff={s-skip_score:.2f})"
