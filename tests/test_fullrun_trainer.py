"""Tests for the full-run training pipeline."""
import sys
import os

src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, src_dir)
os.environ["PYTHONPATH"] = src_dir + os.pathsep + os.environ.get("PYTHONPATH", "")

try:
    import training
    src_training = os.path.join(src_dir, "training")
    if hasattr(training, "__path__") and src_training not in training.__path__:
        training.__path__.append(src_training)
except Exception:
    pass

import random


def test_fullrun_trainer_smoke(tmp_path):
    """The full-run trainer can self-play and train (both networks)."""
    import torch
    from training.fullrun_train import FullRunTrainer

    torch.manual_seed(0)
    random.seed(0)

    ckpt_dir = str(tmp_path / "fullrun_test")
    trainer = FullRunTrainer(seed=0, battle_n_sims=5, device="cpu",
                             ckpt_dir=ckpt_dir, num_workers=1)
    # quick self-play (small)
    trainer.self_play(2)
    assert trainer.stats["runs"] == 2
    # train a meta step
    loss = trainer.train_step(batch_size=16)
    assert loss >= 0.0
    # train a battle step
    bloss = trainer.battle_train_step(batch_size=16)
    assert bloss >= 0.0
    # save/load round trip
    path = trainer.save(str(tmp_path / "fullrun_test" / "t.pt"))
    assert os.path.exists(path)
    trainer2 = FullRunTrainer(seed=1, battle_n_sims=5, device="cpu",
                              ckpt_dir=ckpt_dir, num_workers=1)
    trainer2.load(path)
    assert trainer2.meta_net is not None
    assert trainer2.battle_net is not None


def test_fullrun_trainer_runs_complete():
    """Each self-play run should complete (win or lose) without hanging."""
    import torch
    from training.fullrun_train import FullRunTrainer

    torch.manual_seed(1)
    random.seed(1)
    trainer = FullRunTrainer(seed=1, battle_n_sims=5, device="cpu")
    run = trainer.play_run()
    assert run["outcome"] in (0.0, 1.0)
    print(f"run outcome={run['outcome']}, transitions={len(run['transitions'])}")


def test_elite_warmup_collects_data(tmp_path):
    """elite_warmup should fill elite_replay with grown-deck elite fight data."""
    import torch
    from training.fullrun_train import FullRunTrainer

    torch.manual_seed(4)
    random.seed(4)
    trainer = FullRunTrainer(seed=4, battle_n_sims=5, device="cpu",
                             ckpt_dir=str(tmp_path / "fullrun_test"))
    trainer.elite_warmup(2)
    assert trainer.elite_stats["total"] == 2
    assert len(trainer.elite_replay) > 0, "elite_replay should have data"
    # elite_train_step should run (and not crash on empty battle_replay)
    assert trainer.elite_train_step(batch_size=16) >= 0.0


def test_battle_train_step_updates_weights(tmp_path):
    """battle_train_step should move the battle net weights (finetuning)."""
    import torch
    from training.fullrun_train import FullRunTrainer

    torch.manual_seed(2)
    random.seed(2)
    trainer = FullRunTrainer(seed=2, battle_n_sims=5, device="cpu",
                             ckpt_dir=str(tmp_path / "fullrun_test"), num_workers=1)
    trainer.self_play(2)
    assert len(trainer.battle_replay) > 0, "battle replay should have data"
    before = trainer.battle_net.battle_head.weight.clone()
    for _ in range(3):
        trainer.battle_train_step(batch_size=16)
    after = trainer.battle_net.battle_head.weight
    assert not torch.allclose(before, after), "battle net weights should change"


def test_battle_encounters_recorded(tmp_path):
    """Each battle should record one row per monster with win + kind."""
    import torch
    from training.fullrun_train import FullRunTrainer

    torch.manual_seed(3)
    random.seed(3)
    trainer = FullRunTrainer(seed=3, battle_n_sims=5, device="cpu",
                             ckpt_dir=str(tmp_path / "fullrun_test"))
    run = trainer.play_run()
    enc = run["battle_encounters"]
    assert len(enc) > 0, "run should encounter at least one battle"
    for mid, won, kind, hp_ratio in enc:
        assert isinstance(mid, str) and mid, f"monster id invalid: {mid!r}"
        assert won in (0.0, 1.0)
        assert kind in ("elite", "monster", "boss")
        assert 0.0 <= hp_ratio <= 1.0, f"hp ratio invalid: {hp_ratio}"
    # evaluate_detailed returns 7-tuple incl. per-monster + hp-bucket tables
    # + elite encounter rate
    wr, floor, bwr, hpl, table, hp_table, elite_rate = trainer.evaluate_detailed(1)
    assert wr in (0.0, 1.0)
    assert 0.0 <= elite_rate <= 1.0
    assert isinstance(table, list)
    for row in table:
        assert len(row) == 5  # (winrate, wins, total, mid, kind)
    assert isinstance(hp_table, list)
    for row in hp_table:
        assert len(row) == 5  # (winrate, wins, total, kind, bucket)
        assert row[4] in (0, 1, 2)
