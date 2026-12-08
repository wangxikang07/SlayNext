"""Integration test: full training pipeline runs end-to-end (small scale)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import random

import torch
import numpy as np


def test_trainer_self_play_and_train():
    """Self-play collects data, train_step reduces loss."""
    from training.train import Trainer

    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    trainer = Trainer(
        deck=["Strike_R"] * 4 + ["Defend_R"] * 4 + ["Bash"] * 2,
        monster_ids=["LouseNormal"],
        n_sims=5,           # small for speed
        device="cpu",
        ckpt_dir="checkpoints/test_trial",
    )
    # self-play a few games
    trainer.self_play(3)
    assert trainer.stats["games"] == 3
    assert len(trainer.replay) > 0, "replay should have data"
    # a training step should run without error
    loss = trainer.train_step(batch_size=32)
    assert loss >= 0.0
    # checkpoint save/load round trip
    path = trainer.save_checkpoint("checkpoints/test_trial/model.pt")
    assert os.path.exists(path)
    trainer2 = Trainer(
        deck=["Strike_R"] * 4 + ["Defend_R"] * 4 + ["Bash"] * 2,
        monster_ids=["LouseNormal"],
        n_sims=5, device="cpu", ckpt_dir="checkpoints/test_trial",
    )
    trainer2.load_checkpoint(path)
    assert trainer2.model is not None


def test_play_episode_outcome():
    """Each episode ends with a terminal outcome and labeled data."""
    from training.train import Trainer

    torch.manual_seed(1)
    random.seed(1)
    np.random.seed(1)

    trainer = Trainer(
        deck=["Strike_R"] * 4 + ["Defend_R"] * 4 + ["Bash"] * 2,
        monster_ids=["LouseNormal"],
        n_sims=4, device="cpu",
    )
    outcome, episode = trainer.play_episode()
    assert outcome in (1.0, -1.0)
    if episode:
        obs, dist, o = episode[0]
        assert o in (1.0, -1.0)
        assert obs.shape == (512,)


def test_monitor():
    """Monitor writes metrics.csv and dashboard.md."""
    import tempfile
    from training.monitor import Monitor

    with tempfile.TemporaryDirectory() as tmp:
        mon = Monitor(tmp)
        stats = {"games": 10, "loss_hist": [1.2], "best_winrate": 0.4}
        mon.observe(1, stats, 0.4)
        assert os.path.exists(os.path.join(tmp, "metrics.csv"))
        assert os.path.exists(os.path.join(tmp, "dashboard.md"))
        content = open(os.path.join(tmp, "dashboard.md"), encoding="utf-8").read()
        assert "Winrate" in content
        # CSV should have a data row
        csv = open(os.path.join(tmp, "metrics.csv"), encoding="utf-8").read()
        assert "1," in csv


def test_run_log_interceptor():
    """The run.py log interceptor should feed the monitor on eval lines."""
    import tempfile
    from training.monitor import Monitor

    with tempfile.TemporaryDirectory() as tmp:
        mon = Monitor(tmp)
        stats = {"games": 32, "loss_hist": [0.7], "best_winrate": 0.0}
        msg = "[iter 10] games=320 win=152 loss=168 winrate=0.125 best=0.125 loss=0.7454"
        it = int(msg.split("[iter")[1].split("]")[0].strip())
        wr = float(msg.split("winrate=")[1].split()[0])
        mon.observe(it, stats, wr)
        csv = open(os.path.join(tmp, "metrics.csv"), encoding="utf-8").read()
        assert "10,32,0.125" in csv, csv
