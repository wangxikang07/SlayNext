"""A single NaN row used to kill a multi-hour training run.

On 2026-10-29 the ep12 run died at step 4612 inside
``C:/actions-runner/_work/pytorch/pytorch/builder/windows/pytorch/aten/src/ATen/native/cuda/Loss.cu:106``,
an assertion inside ``binary_cross_entropy`` that names the kernel and never the
sample that carried the non-finite value. These tests pin the repair path so the
next bad row costs a log line instead of 90 minutes of rollouts.
"""

import numpy as np
import pytest

from slay_next.training import train_coevolution as tc


def _make_batch(n=4, obs_dim=460, n_actions=76):
    rng = np.random.default_rng(0)
    return dict(
        obs=rng.random((n, obs_dim), dtype=np.float32),
        mask=np.ones((n, n_actions), dtype=np.float32),
        target_pi=rng.random((n, n_actions), dtype=np.float32),
        target_val=rng.random(n, dtype=np.float32),
        target_win=rng.integers(0, 2, size=n).astype(np.float32),
        target_hp_delta=rng.random(n, dtype=np.float32),
        target_dmg=rng.random(n, dtype=np.float32),
    )


def _sanitize(batch):
    return tc.sanitize_battle_arrays(
        batch["obs"], batch["mask"], batch["target_pi"], batch["target_val"],
        batch["target_win"], batch["target_hp_delta"], batch["target_dmg"])


def test_a_clean_batch_is_passed_through_silently():
    batch = _make_batch()
    out = _sanitize(batch)
    arrays, report = out[:7], out[7]
    assert report == ""
    for name, arr in zip(tc.DEFAULT_BATTLE_DATA_FIELDS, arrays):
        assert np.array_equal(arr, batch[name]), name


def test_a_nan_observation_is_replaced_and_named():
    batch = _make_batch()
    batch["obs"][2, 17] = np.nan
    batch["obs"][0, 3] = np.inf
    out = _sanitize(batch)
    assert out[7].startswith("obs: 2/")
    assert "non-finite" in out[7]
    assert np.isfinite(out[0]).all()
    assert out[0][2, 17] == 0.0 and out[0][0, 3] == 0.0


def test_a_non_finite_target_is_reported_separately_from_obs():
    batch = _make_batch()
    batch["target_val"][1] = np.nan
    out = _sanitize(batch)
    assert "target_val: 1/" in out[7]
    assert "obs:" not in out[7]
    assert np.isfinite(out[3]).all()


def test_a_target_win_outside_the_unit_interval_is_clamped():
    batch = _make_batch()
    batch["target_win"][0] = 3.0
    batch["target_win"][1] = -0.5
    out = _sanitize(batch)
    assert "target_win: range" in out[7]
    assert out[4].min() == 0.0 and out[4].max() == 1.0


def test_the_report_counts_match_the_number_of_bad_rows():
    batch = _make_batch(n=8)
    batch["target_dmg"][:3] = np.nan
    out = _sanitize(batch)
    assert "target_dmg: 3/8" in out[7]


def test_the_environment_frontier_does_not_produce_a_nan():
    # The ep12 crash was data-dependent, so the repair must be proven on the
    # actual forward pass rather than on the arrays alone: a NaN obs used to
    # reach the BCE kernel and assert there.
    import torch
    from slay_next.models.entity_transformer import EntityTransformer

    net = EntityTransformer(obs_dim=460, action_dim=76, d_model=32, n_heads=2, n_layers=1)
    batch = _make_batch(n=4)
    batch["obs"][1, 5] = np.nan
    arrays = _sanitize(batch)[:7]
    obs = torch.from_numpy(arrays[0])
    with torch.no_grad():
        logits, values = net(obs)[:2]
    assert torch.isfinite(logits).all() and torch.isfinite(values).all()
