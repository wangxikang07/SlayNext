"""Tests for Epoch 6 + legacy compatibility in tools/train_status.py."""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import train_status as ts


def _write_epoch6_fixture(tmp_path: Path, *, completed: bool = False, pending_eval_only: bool = False) -> tuple[Path, Path, Path]:
    ckdir = tmp_path / "checkpoints" / "epoch6_demo"
    ckdir.mkdir(parents=True)
    log_p = tmp_path / "checkpoints" / "epoch6_demo.log"
    ev_p = tmp_path / "checkpoints" / "epoch6_demo.events.jsonl"

    (ckdir / "run_config.json").write_text(
        json.dumps(
            {
                "games": 40000,
                "workers": 48,
                "mcts_sims": 50,
                "eval_every": 2048,
                "ckpt_every": 32,
                "scaffold_keys": 0,
                "preset": "epoch6",
                "device": "cuda",
                "search_root": "puct",
                "search_prior_tau": 1.6,
                "swa_top_k": 3,
                "log_file": "checkpoints/epoch6_demo.log",
                "_meta": {"git_sha": "36e5e6b", "sim_version": "epoch6-clean-arch"},
            }
        ),
        encoding="utf-8",
    )
    (ckdir / "playout_weights.json").write_text(
        json.dumps({"version": 27, "accepted_updates": 26, "nnue": [0.1]}),
        encoding="utf-8",
    )

    t0 = time.time() - 3600.0
    events = [
        {
            "kind": "step",
            "t": t0,
            "done": 2032,
            "total": 40000,
            "floor": 41.2,
            "act1": 85.0,
            "act2": 50.0,
            "act3": 25.0,
            "a4": 4.0,
            "gph": 1750.0,
            "batch": 30.0,
            "rollout": 10.0,
            "learner": 20.0,
            "combat_loss": 7.5,
            "macro_loss": 1.25,
            "buffer": 25000,
            "temp": 0.90,
            "b_lr": 1.0e-4,
        },
        {
            "kind": "step",
            "t": t0 + 30.0,
            "done": 2048,
            "total": 40000,
            "floor": 42.5,
            "act1": 86.2,
            "act2": 52.4,
            "act3": 28.1,
            "a4": 5.0,
            "gph": 1720.0,
            "batch": 32.0,
            "rollout": 9.0,
            "learner": 23.0,
            "combat_loss": 7.1,
            "macro_loss": 1.21,
            "buffer": 25000,
            "temp": 0.89,
            "b_lr": 1.0e-4,
        },
        {"kind": "battle", "t": t0 + 30.0, "kl": 0.021, "ev": 0.97, "samples": 12000},
        {"kind": "reward", "t": t0 + 30.0, "floor_pct": 60.0, "hp_pct": -5.0, "win_pct": 45.0, "reward_total": 12.0},
        {
            "kind": "run_cum",
            "t": t0 + 30.0,
            "n": 200,
            "floor": 39.5,
            "act3": 62,
            "act3_pct": 31.0,
            "act4": 8,
            "heart": 3,
            "heart_pct": 1.5,
            "keys": [50, 18, 64],
            "card_picks": 2500,
            "card_offers": 3400,
            "recall_takes": 80,
            "campfire_steps": 1200,
            "boss_relic_picks": {"SneckoEye": 40, "FusionHammer": 30},
            "crashed": 0,
        },
    ]
    ev_p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    log_lines = [
        "[CO-TRAIN] Device=cuda workers=48 mcts_sims=50 SIM_VERSION=epoch6-clean-arch",
        "[LOAD] Macro: checkpoints/epoch6_overhaul/latest_macro.pt (step 0, best_floor=46.39)",
        "[CO-TRAIN] Starting streaming co-training for 40000 games (from 0)...",
        "[DECK-CF] eval=16 added=5 buf=84 (0.32s)",
        "[PLAYOUT] accepted=True v=27 val_ce=1.6300->1.6290 acc=66.2% boss_ce=1.590->1.588 nnue=on n=12000",
        "[WATCHDOG][DRIFT] done=2048 camp_rest15_low=0.50 | lr_mult=(1.00,1.00)",
        "[PLATEAU-ESCAPE] done=2048 metric=46.80 cycle=1 -> soft LR restart (0.65x), Boss MCTS+entropy pulse",
        "[GATE 2 PAIRED] 100 common sealed seeds: mean diff +0.67 floors, SE 1.10 -> lower 95% bound -1.13 vs -3.00 non-inferiority margin -> PASS",
        "[SWA] k=2 scores=[46.50, 47.06] confirm=47.35 vs EMA=46.90",
        "[GATE 2 CONFIRM (SWA)] 200 seeds: diff +0.55 -> PASS",
        "[EVAL-CALIBER] this=46.80 best_score=46.80 (NEW CHAMPION) | sealed_best=47.06",
    ]
    if not pending_eval_only:
        log_lines.append(
            "[2048/40000] Eval -> Fixed Pure (30): 32.07 | Funnel: A1_clr=76.7% [59.1%, 88.2%], A2_clr=30.0%, A3_clr=10.0%, A4_rch=0.0%, Heart_rch=0.0%, Heart_win=0.0% | "
            "Dynamic Search (30): 46.80 | Funnel: A1_clr=96.7%, A2_clr=80.0%, A3_clr=66.7%, A4_rch=16.7%, Heart_rch=16.7%, Heart_win=6.7% | "
            "Camp: 15%HP:R1.00/S0.00 | 3981s *NEW CHAMPION (SWA Verified)!"
        )
    if completed:
        log_lines.append("[DONE] Co-evolution training finished!")
    log_p.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return ckdir, log_p, ev_p


def test_parse_epoch6_state_and_render(tmp_path: Path):
    ckdir, log_p, ev_p = _write_epoch6_fixture(tmp_path)
    state = ts.parse_training_state(ckpt_dir=str(ckdir), root=tmp_path)

    assert state["run_name"] == "epoch6_demo"
    assert state["current_step"] == 2048
    assert state["total_games"] == 40000
    assert state["sim_version"] == "epoch6-clean-arch"
    assert state["git_sha"] == "36e5e6b"
    assert state["act3_ema"] == 28.1
    assert state["battle_kl"] == 0.021
    assert state["battle_ev"] == 0.97
    assert state["deck_cf"]["buf"] == 84
    assert state["playout"]["latest"]["version"] == 27
    assert state["plateau"]["cycles"] == 1
    assert state["run_cum"]["n"] == 200
    assert state["goal_progress"]["best_act3_clr_pct"] == 66.7
    assert len(state["eval_history"]) == 1
    ev = state["eval_history"][0]
    assert ev["pure_floor"] == 32.07
    assert ev["search_floor"] == 46.8
    assert ev["search_a3_clr_pct"] == 66.7
    assert ev["gate2_verdict"] == "PASS"
    assert ev["confirm_kind"] == "SWA"
    assert ev["is_champ"] is True

    cli = ts.render_cli_dashboard(state, clear_screen=False)
    assert "epoch6_demo" in cli
    assert "Playout=v27" in cli
    assert "Deck-CF buf=84" in cli
    assert "66.7%" in cli
    assert "CHAMPION (SWA)" in cli


def test_evaluating_status_detected_when_pid_alive_on_eval_step(tmp_path: Path, monkeypatch):
    ckdir, log_p, ev_p = _write_epoch6_fixture(tmp_path, pending_eval_only=True)
    lock_p = ckdir / "TRAINING_ACTIVE.lock"
    lock_p.write_text("pid=999999\nstarted=2026-11-21T13:00:00\n", encoding="utf-8")
    monkeypatch.setattr(ts, "_is_pid_alive", lambda pid: pid == 999999)

    state = ts.parse_training_state(ckpt_dir=str(ckdir), root=tmp_path)
    assert state["status"] == "evaluating"
    assert state["is_evaluating"] is True
    assert state["is_active"] is True
    assert state["pending_eval"]["gate2"]["verdict"] == "PASS"


def test_completed_status_when_done_marker_present(tmp_path: Path):
    ckdir, _, _ = _write_epoch6_fixture(tmp_path, completed=True)
    state = ts.parse_training_state(ckpt_dir=str(ckdir), root=tmp_path)
    assert state["status"] == "completed"
    assert state["is_completed"] is True


def test_legacy_log_fallback_parsing(tmp_path: Path):
    log_p = tmp_path / "logs" / "coevolution_20000_legacy.log"
    log_p.parent.mkdir(parents=True)
    log_p.write_text(
        "\n".join(
            [
                "Engine SIM_VERSION: fidelity36-act4-heart-epoch2",
                "co-training pipeline for 20000 games",
                "workers: 12 | mcts_sims: 50",
                "[STEP 512/20000] Standard Floor: 34.50 | Combat loss: 1.2300 (buf: 12000) | Macro loss: 0.4500 | Temp: 1.10 | bLR: 1.0e-04 | 900 g/h",
                "[512/20000] Eval -> Fixed Pure (30): 25.00 | Dynamic Search (30): 38.50 [A1: 25/30 clear, A2: 15/30 clear, A3: 6/30 reach, Win: 1/30] | Camp: 15%HP:R1/S0 | 400s",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    state = ts.parse_training_state(log_path=str(log_p), root=tmp_path)
    assert state["current_step"] == 512
    assert state["total_games"] == 20000
    assert state["std_floor"] == 34.5
    assert state["eval_history"][0]["search_floor"] == 38.5
    assert state["eval_history"][0]["search_win_cnt"] == 1


def test_discover_training_runs_prefers_live_pid_and_uses_clean_names(tmp_path: Path, monkeypatch):
    ck1 = tmp_path / "checkpoints" / "old_run"
    ck1.mkdir(parents=True)
    (ck1 / "run_config.json").write_text("{}", encoding="utf-8")

    ck2 = tmp_path / "checkpoints" / "live_run"
    ck2.mkdir(parents=True)
    (ck2 / "run_config.json").write_text("{}", encoding="utf-8")
    (ck2 / "TRAINING_ACTIVE.lock").write_text("pid=424242\n", encoding="utf-8")

    lg = tmp_path / "logs" / "coevolution_old_one.log"
    lg.parent.mkdir(parents=True)
    lg.write_text("[CO-TRAIN] Device=cuda workers=12 mcts_sims=50 SIM_VERSION=x\n", encoding="utf-8")

    monkeypatch.setattr(ts, "_is_pid_alive", lambda pid: pid == 424242)
    runs = ts.discover_training_runs(root=tmp_path)
    assert runs[0]["name"] == "live_run"
    assert runs[0]["pid_alive"] is True
    log_entry = next(r for r in runs if "coevolution_old_one" in (r.get("log_path") or ""))
    assert log_entry["name"] == "coevolution_old_one"


def test_web_dashboard_serves_html_and_status_json(tmp_path: Path):
    ckdir, log_p, _ = _write_epoch6_fixture(tmp_path)
    handler = ts._make_handler({"log": str(log_p), "ckpt_dir": str(ckdir), "events": None})
    with ts._ThreadingTCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as resp:
                html = resp.read().decode("utf-8")
                assert "SlayNext Epoch 6" in html
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                assert data["current_step"] == 2048
                assert data["run_name"] == "epoch6_demo"
        finally:
            httpd.shutdown()
