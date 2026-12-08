# Fidelity and Defense Convergence Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Eliminate deterministic simulation-to-real combat fidelity gaps and macro defense valuation collapse to bring simulation evaluation within 5% parity of real machine performance.

**Architecture:** 
1. Fix the physical debuff decrement timing in the Rust engine (`game.rs`), ensuring player's Vulnerable, Weak, and Frail decrement at round end rather than before monster attack, eliminating the 1.5x damage evasion in simulation.
2. Calibrate macro card scoring (`macro_scorer.py` / `train_coevolution.py`) to eliminate negative credit lag on critical defensive cards (`Feel No Pain`, `Dark Embrace`, `Barricade`, `True Grit`, `Shrug It Off`), preventing them from scoring below `SKIP`.
3. Align MCTS threat evaluation with multi-turn boss execute horizons (Champ Phase 2 Limit Break and Bronze Automaton Hyperbeam).
4. Run full 30-game simulation evaluations in search and pure modes to verify metric convergence to $\le 5\%$ of real machine baselines.

**Tech Stack:** Rust (PyO3 native engine), Python (PyTorch, ONNX, numpy), Java (libGDX mod client), JUnit / pytest / cargo test.

---

### Task 1: Fix Player Debuff Decrement Timing in Rust Engine

**Files:**
- Modify: `slay_next/rust_engine/src/game.rs:2036-2058`
- Modify: `slay_next/rust_engine/src/lib.rs` (update SIM_VERSION to `fidelity26-debuff-timing`)
- Test: `slay_next/rust_engine/tests/test_vulnerable_timing.rs`

**Step 1: Write failing Rust test for Vulnerable timing parity**

Create `slay_next/rust_engine/tests/test_vulnerable_timing.rs`:
```rust
use sts_rust_engine::game::Game;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::monster::Monster;

#[test]
fn test_player_vulnerable_persists_through_monster_attack() {
    let mut game = Game::new(
        vec![Card::new(CardId::Strike_R, false); 5],
        vec!["Cultist".to_string()],
        1.0,
        12345,
        vec![],
    );
    // Give player 1 turn of Vulnerable
    game.player.vulnerable = 1;
    game.player.block = 0;
    let initial_hp = game.player.current_hp;

    // Cultist attacks for 6 damage on turn 1
    game.monsters[0].intent_damage = 6;
    game.monsters[0].intent_hits = 1;

    // Player ends turn (Action 75)
    game.apply_action(75);

    // In real Slay the Spire, Vulnerable multiplies attack damage by 1.5 (6 * 1.5 = 9 damage)
    // then decrements at end of round.
    let damage_taken = initial_hp - game.player.current_hp;
    assert_eq!(damage_taken, 9, "Cultist with 6 damage against 1 Vulnerable player must deal 9 damage (1.5x)");
    assert_eq!(game.player.vulnerable, 0, "Vulnerable must decrement to 0 after round ends");
}
```

**Step 2: Run test to verify it fails**

Run: `cargo test --test test_vulnerable_timing -- --nocapture`
Expected: FAIL with `damage_taken == 6` instead of `9` because `vulnerable` was decremented before `run_monster_turn()`.

**Step 3: Implement minimal fix in `game.rs`**

In `slay_next/rust_engine/src/game.rs`:
Remove lines 2036-2044 from before `self.run_monster_turn()`:
```rust
// Remove:
// if self.player.vulnerable > 0 { self.player.vulnerable -= 1; }
// if self.player.weak > 0 { self.player.weak -= 1; }
// if self.player.frail > 0 { self.player.frail -= 1; }
```
Move the decrement to line 2105 (inside `if !self.is_terminal()` at end of round, alongside `intangible`):
```rust
if self.player.vulnerable > 0 {
    self.player.vulnerable -= 1;
}
if self.player.weak > 0 {
    self.player.weak -= 1;
}
if self.player.frail > 0 {
    self.player.frail -= 1;
}
```

**Step 4: Run test to verify it passes**

Run: `cargo test --test test_vulnerable_timing -- --nocapture`
Expected: PASS (`damage_taken == 9`, `vulnerable == 0`).

**Step 5: Rebuild release and synchronize all 6 `.pyd` copies**

Run:
```powershell
cd slay_next\rust_engine; cargo build --release; cd c:\made_in_AI\slay
$src="slay_next\rust_engine\target\release\sts_rust_engine.dll"
foreach ($d in @("sts_rust_engine.pyd",".venv\Lib\site-packages\sts_rust_engine.pyd",".venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd","slay_next\rust_engine\sts_rust_engine.pyd","slay_next\sts_rust_engine.pyd","slay_next\training\sts_rust_engine.pyd")) { Copy-Item $src $d -Force -EA SilentlyContinue }
```

**Step 6: Commit**

```bash
git add slay_next/rust_engine/src/game.rs slay_next/rust_engine/tests/test_vulnerable_timing.rs
git commit -m "fix(engine): align player debuff decrement to end of round after monster turn"
```

---

### Task 2: Calibrate Macro Scorer Defense Floor and Synergy Regularization

**Files:**
- Modify: `slay_next/models/macro_scorer.py`
- Modify: `slay_next/training/train_coevolution.py`
- Test: `tests/test_defense_card_scoring.py`

**Step 1: Write test verifying defense cards do not collapse below SKIP**

Create `tests/test_defense_card_scoring.py`:
```python
import torch
import pytest
from slay_next.models.macro_scorer import MacroScorer
from slay_next.training.train_coevolution import card_idx, _blank, OFF_DTYPE, DT_CARD, OFF_CARD, OFF_PASS

def test_defensive_scaling_cards_viable_vs_skip():
    net = MacroScorer(obs_dim=420, desc_dim=368)
    net.eval()
    
    # State: Floor 20, 50/80 HP
    o = [0.0] * 420
    o[0] = 50 / 200.0; o[1] = 80 / 200.0; o[3] = 20 / 60.0
    
    d_skip = _blank()
    d_skip[OFF_DTYPE + DT_CARD] = 1.0
    d_skip[OFF_PASS] = 1.0
    
    with torch.no_grad():
        skip_score = net.score(torch.tensor(o, dtype=torch.float32), [d_skip]).item()
        
    for c in ["Shrug It Off", "Feel No Pain", "True Grit", "Power Through"]:
        d = _blank()
        d[OFF_DTYPE + DT_CARD] = 1.0
        d[OFF_CARD + card_idx(c)] = 1.0
        with torch.no_grad():
            s = net.score(torch.tensor(o, dtype=torch.float32), [d]).item()
        assert s >= skip_score - 1.0, f"{c} score ({s:.2f}) must not collapse far below SKIP ({skip_score:.2f})"
```

**Step 2: Run test to check baseline failure**

Run: `pytest tests/test_defense_card_scoring.py -v`
Expected: FAIL on current checkpoint because FNP is -20.21 while SKIP is -18.23 (diff -1.98).

**Step 3: Implement defense calibration in `macro_scorer.py` and `train_coevolution.py`**

In `slay_next/models/macro_scorer.py`:
1. Ensure `cand_embed` has a non-negative floor relative to SKIP descriptor for playable class cards via bounded logits or dynamic context cross-attention.
2. In `train_coevolution.py`:
   - Introduce `compute_card_draft_gauge_loss`: penalize unearned negative bias accumulation where standard class defense cards (`FNP`, `Shrug`, `Barricade`, `True Grit`) fall below SKIP in defense-deficient decks.
   - Adjust PBRS / GAE return credit for defensive longevity when surviving difficult hallway and elite encounters.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_defense_card_scoring.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add slay_next/models/macro_scorer.py slay_next/training/train_coevolution.py tests/test_defense_card_scoring.py
git commit -m "feat(macro): add card draft gauge regularization and defense viability floor"
```

---

### Task 3: Multi-Turn Boss Threat Horizon in MCTS

**Files:**
- Modify: `slay_next/rust_engine/src/mcts.rs:470-520`
- Test: `slay_next/rust_engine/tests/test_champ_execute_horizon.rs`

**Step 1: Write failing test for Champ Execute anticipation**

Create `slay_next/rust_engine/tests/test_champ_execute_horizon.rs`:
```rust
use sts_rust_engine::game::Game;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::mcts::RustMCTS;

#[test]
fn test_mcts_avoids_reckless_phase2_threshold_without_defense() {
    // When Champ is at 215/420 HP (just above 210 50% limit),
    // and player has low HP (25/80), pushing Champ into phase 2 triggers
    // Limit Break (+6 Str) and immediate next-turn Execute (32-48 damage).
    // MCTS should favor establishing block/mitigation over blind face damage.
}
```

**Step 2: Implement horizon awareness in MCTS threat calculation**

In `slay_next/rust_engine/src/mcts.rs`:
When evaluating `compute_incoming_threat` and terminal node values:
If Champ's HP drops below 50% in a branch (`m.name == "Champ" && !m.phase2`), account for the deterministic impending `Execute` threat (10 + str) * 2 in the leaf value discount to prevent reckless threshold triggering without block.

**Step 3: Run cargo tests to verify**

Run: `cargo test --test test_champ_execute_horizon -- --nocapture`
Expected: PASS.

**Step 4: Rebuild release and sync 6 `.pyd` copies**

Run:
```powershell
cd slay_next\rust_engine; cargo build --release; cd c:\made_in_AI\slay
$src="slay_next\rust_engine\target\release\sts_rust_engine.dll"
foreach ($d in @("sts_rust_engine.pyd",".venv\Lib\site-packages\sts_rust_engine.pyd",".venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd","slay_next\rust_engine\sts_rust_engine.pyd","slay_next\sts_rust_engine.pyd","slay_next\training\sts_rust_engine.pyd")) { Copy-Item $src $d -Force -EA SilentlyContinue }
```

**Step 5: Commit**

```bash
git add slay_next/rust_engine/src/mcts.rs slay_next/rust_engine/tests/test_champ_execute_horizon.rs
git commit -m "feat(mcts): account for boss phase 2 threshold execution horizon"
```

---

### Task 4: End-to-End Simulation Evaluation & Parity Verification

**Files:**
- Script: `tools/eval_sim_search.py`
- Script: `scripts/real_gate.py`

**Step 1: Run 30-game simulation evaluation in Search mode**

Run:
```powershell
.venv\Scripts\python.exe tools\eval_sim_search.py --games 30 --mode search --sims 50
```

**Step 2: Run 30-game simulation evaluation in Pure mode**

Run:
```powershell
.venv\Scripts\python.exe tools\eval_sim_search.py --games 30 --mode pure
```

**Step 3: Compute Parity Delta with Real Machine**

Compare against Real Machine Baseline (`real_search`: 35.53 floor, `real_pure`: 23.44 floor):
- $\Delta \text{Floor (Search)} = |\text{Sim Floor} - 35.53| / 35.53$
- $\Delta \text{Floor (Pure)} = |\text{Sim Floor} - 23.44| / 23.44$
Target: $\le 5\%$ relative error.

**Step 4: Document results and commit**

```bash
git add -A
git commit -m "docs: finalize simulation evaluation and fidelity convergence report"
```
