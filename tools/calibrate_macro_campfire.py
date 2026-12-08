#!/usr/bin/env python3
"""SlayNext MacroScorer Comprehensive Campfire Advantage Calibration Tool.

Performs robust health-responsive calibration across realistic observation states
(neutral, starter deck, mid-run deck, active relics) so that:
1. At 100% HP: Smith strictly beats Rest (margin >= 2.0).
2. At 85% HP: Smith beats Rest (margin >= 1.0).
3. At 30% HP: Rest strictly beats Smith (margin >= 3.0).
4. Preserves card drafting scores (defense cards, skip, attack cards) via L2 anchor.
"""

import copy
import os
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.models.macro_scorer import MacroScorer
from slay_next.training.train_coevolution import (
    _blank, OFF_DTYPE, DT_REST, OFF_REST, OFF_SPRICE,
    compute_card_draft_gauge_loss, card_idx, DT_CARD, OFF_CARD, OFF_PASS
)


def calibrate_macro_state_dict(sd: dict, lr: float = 3e-4, max_steps: int = 120) -> dict:
    """Calibrates MacroScorer state_dict across realistic diverse observation states."""
    sd_new = copy.deepcopy(sd)
    m = MacroScorer(obs_dim=420, desc_dim=368)
    m.load_state_dict(sd_new)

    orig_params = {k: v.clone().detach() for k, v in m.named_parameters()}
    opt = torch.optim.Adam(m.parameters(), lr=lr)

    # 1. Neutral (empty) state
    obs_list = []
    o1 = [0.0] * 420; o1[0] = 0.4; o1[1] = 0.4; o1[3] = 0.4
    obs_list.append(o1)

    # 2. Starter deck state
    o2 = [0.0] * 420; o2[0] = 80.0 / 200.0; o2[1] = 80.0 / 200.0; o2[3] = 10.0 / 60.0
    o2[14] = 0.5  # Strike
    o2[15] = 0.4  # Defend
    o2[234 + 86] = 1.0  # Burning Blood
    obs_list.append(o2)

    # 3. Real Act 2 state from checkpoint debug dump if available
    debug_path = ROOT / "scratch" / "campfire_debug.pt"
    if debug_path.exists():
        data = torch.load(debug_path, weights_only=False)
        real_obs = data["obs"]
        obs_list.append(list(real_obs))
        # 4. Half-deck variant
        obs_list.append([x * 0.5 for x in real_obs])

    # 5. Diverse multi-relic mid/late game states (prevent linear weight relic accumulation bias)
    # 5. Diverse multi-relic mid/late game states (prevent linear weight relic accumulation bias)
    import random
    rng = random.Random(42)
    # Include the real Act 2 8-relic set observed in real play
    o_real_act2 = [0.0] * 420; o_real_act2[0] = 0.40; o_real_act2[1] = 0.40; o_real_act2[3] = 29.0 / 60.0
    for idx in [1, 52, 61, 62, 86, 89, 91, 120]:
        o_real_act2[234 + idx] = 1.0
    obs_list.append(o_real_act2)

    for _ in range(24):
        o_rand = [0.0] * 420
        o_rand[0] = rng.uniform(0.35, 0.50)
        o_rand[1] = o_rand[0] # base max_hp
        o_rand[3] = rng.uniform(0.20, 0.85) # floor
        # random cards (10 to 35 cards)
        num_cards = rng.randint(10, 35)
        for _ in range(num_cards):
            c_idx = rng.randint(0, 219)
            o_rand[14 + c_idx] += 1.0 / 40.0
        # random relics (2 to 20 relics)
        num_relics = rng.randint(2, 20)
        for r_idx in rng.sample(range(178), num_relics):
            o_rand[234 + r_idx] = 1.0
        # deck stats
        o_rand[412 + 0] = num_cards / 40.0
        obs_list.append(o_rand)

    print(f"  Calibrating across {len(obs_list)} diverse game states...")

    d_s = _blank(); d_s[OFF_DTYPE + DT_REST] = 1.0; d_s[OFF_REST + 1] = 1.0; d_s[OFF_SPRICE] = 0.6
    d_r = _blank(); d_r[OFF_DTYPE + DT_REST] = 1.0; d_r[OFF_REST + 0] = 1.0

    for step in range(1, max_steps + 1):
        opt.zero_grad()
        camp_loss = torch.tensor(0.0)
        for o in obs_list:
            max_hp = o[1] * 200.0 if o[1] > 0 else 80.0
            
            # 100% HP: Smith >= Rest + 2.0
            o_100 = list(o); o_100[0] = max_hp / 200.0
            d_r_100 = list(d_r); d_r_100[OFF_SPRICE] = 0.0
            sc_100 = m.score(torch.tensor(o_100, dtype=torch.float32), [d_r_100, d_s])
            camp_loss = camp_loss + torch.relu(2.0 - (sc_100[1] - sc_100[0])) ** 2

            # 85% HP: Smith >= Rest + 1.0
            o_85 = list(o); o_85[0] = 0.85 * max_hp / 200.0
            d_r_85 = list(d_r); d_r_85[OFF_SPRICE] = 0.15
            sc_85 = m.score(torch.tensor(o_85, dtype=torch.float32), [d_r_85, d_s])
            camp_loss = camp_loss + torch.relu(1.0 - (sc_85[1] - sc_85[0])) ** 2

            # 30% HP: Rest >= Smith + 3.0
            o_30 = list(o); o_30[0] = 0.30 * max_hp / 200.0
            d_r_30 = list(d_r); d_r_30[OFF_SPRICE] = 0.70
            sc_30 = m.score(torch.tensor(o_30, dtype=torch.float32), [d_r_30, d_s])
            camp_loss = camp_loss + torch.relu(3.0 - (sc_30[0] - sc_30[1])) ** 2

        # Card draft gauge loss to preserve defensive card values
        card_loss = compute_card_draft_gauge_loss(m, weight=0.5)

        # L2 parameter anchor to prevent unneeded drift
        anchor_loss = 0.005 * sum(torch.sum((p - orig_params[n]) ** 2) for n, p in m.named_parameters())

        total_loss = camp_loss + card_loss + anchor_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        if step % 25 == 0 or step == 1 or camp_loss.item() < 1e-4:
            print(f"    Step {step:3d} | Total: {total_loss.item():.4f} | Camp: {camp_loss.item():.4f} | Card: {card_loss.item():.4f}")
            if camp_loss.item() < 1e-4 and step >= 50:
                break

    # Verification on test states
    print("\n  [Verification on Real State]:")
    test_o = obs_list[-1]
    for hp_pct in [0.30, 0.60, 0.85, 1.00]:
        o = list(test_o)
        o[0] = hp_pct * 85.0 / 200.0
        o[1] = 85.0 / 200.0
        d_rest = list(d_r); d_rest[OFF_SPRICE] = min(1.0, max(0.0, 1.0 - hp_pct))
        scores = m.score(torch.tensor(o, dtype=torch.float32), [d_rest, d_s])
        diff = scores[1].item() - scores[0].item()
        p_smith = torch.softmax(scores, dim=0)[1].item()
        choice = "SMITH" if diff > 0 else "REST"
        print(f"    HP {int(hp_pct*100):3d}%: Rest={scores[0].item():6.2f}, Smith={scores[1].item():6.2f}, Delta(S-R)={diff:+6.2f} -> {choice} (p_smith={p_smith:.3f})")

    # Card verification
    o_card = [0.0] * 420; o_card[0] = 50 / 200.0; o_card[1] = 80 / 200.0; o_card[3] = 20 / 60.0
    d_skip = _blank(); d_skip[OFF_DTYPE + DT_CARD] = 1.0; d_skip[OFF_PASS] = 1.0
    skip_score = m.score(torch.tensor(o_card, dtype=torch.float32), [d_skip]).item()
    print(f"\n  [Card Verification at Floor 20] SKIP = {skip_score:.4f}")
    for c in ["ShrugItOff", "FeelNoPain", "Impervious", "Immolate"]:
        d_c = _blank(); d_c[OFF_DTYPE + DT_CARD] = 1.0; d_c[OFF_CARD + card_idx(c)] = 1.0
        s_c = m.score(torch.tensor(o_card, dtype=torch.float32), [d_c]).item()
        print(f"    {c:<12}: {s_c:.4f} (vs SKIP: {s_c - skip_score:+.4f})")

    return m.state_dict()


def calibrate_checkpoint(ckpt_path: str | Path, backup: bool = True) -> None:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        return

    print(f"\n[CALIBRATE] Processing checkpoint: {ckpt_path}")
    if backup:
        bak_path = ckpt_path.with_suffix(".pt.bak")
        if not bak_path.exists():
            import shutil
            shutil.copyfile(ckpt_path, bak_path)
            print(f"  Backed up to: {bak_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    modified = False

    if "net" in ckpt:
        print("  Calibrating 'net' state dict...")
        ckpt["net"] = calibrate_macro_state_dict(ckpt["net"])
        modified = True

    if "ema" in ckpt:
        print("  Calibrating 'ema' state dict...")
        ckpt["ema"] = calibrate_macro_state_dict(ckpt["ema"])
        modified = True

    if not modified and "net.0.weight" in ckpt:
        print("  Calibrating raw state dict...")
        ckpt = calibrate_macro_state_dict(ckpt)
        modified = True

    if modified:
        torch.save(ckpt, ckpt_path)
        print(f"  Successfully saved calibrated checkpoint: {ckpt_path}")


if __name__ == "__main__":
    target = ROOT / "checkpoints" / "coevolution" / "best_macro.pt"
    calibrate_checkpoint(target)
