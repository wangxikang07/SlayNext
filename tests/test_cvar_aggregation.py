"""
Unit tests for Multi-Determinization ISMCTS CVaR / Lower-Bound robust aggregation logic.
Validates that high-variance speculative actions (clairvoyance hallucinations)
are properly penalized in favor of robust, survival-preserving actions.
"""

import numpy as np
import pytest

def compute_robust_q(q_samples_per_action, lambda_risk=0.40):
    """
    Computes Q_robust for each action given samples from D determinizations:
    Q_robust(a) = mean(Q_d(a)) - lambda_risk * std(Q_d(a))
    """
    robust_scores = {}
    for act, samples in q_samples_per_action.items():
        if not samples:
            continue
        arr = np.array(samples, dtype=np.float32)
        mean_q = float(np.mean(arr))
        std_q = float(np.std(arr))
        robust_scores[act] = mean_q - lambda_risk * std_q
    return robust_scores

def test_speculative_action_penalized():
    """
    Action 0 (Defend/Robust): Consistent survival across all 3 draw permutations (Q: 10.0, 10.0, 10.0).
    Action 1 (Greedy Attack / Draw Gamble):
      In permutations 1 & 2, it draws high damage (Q: 16.0, 16.0).
      In permutation 3 (unlucky draw), player takes lethal unblocked damage (Q: -10.0).
    Under pure mean (naive search / single det 0):
      Mean(Action 1) = 7.33 > Mean(Action 0) = 10.0? Wait: (16+16-10)/3 = 7.33.
      Under single det (det 0): Action 1 has 16.0 > 10.0 -> Naive agent greedily chooses Action 1 and dies!
    Under Robust Q (CVaR / Lower Bound):
      Mean(Action 1) = 7.33, Std(Action 1) = 12.26
      Robust Q(Action 1) = 7.33 - 0.40 * 12.26 = 2.43
      Robust Q(Action 0) = 10.0 - 0.40 * 0.0 = 10.0
      Action 0 wins decisively!
    """
    samples = {
        0: [10.0, 10.0, 10.0],
        1: [16.0, 16.0, -10.0]
    }
    scores = compute_robust_q(samples, lambda_risk=0.40)
    assert scores[0] > scores[1], f"Robust action 0 ({scores[0]:.2f}) must beat speculative action 1 ({scores[1]:.2f})"

def test_unanimous_superiority_preservation():
    """
    When an action is strictly better across all permutations,
    it should remain top-ranked even with variance penalty.
    """
    samples = {
        0: [5.0, 6.0, 5.5],
        1: [12.0, 14.0, 13.0]
    }
    scores = compute_robust_q(samples, lambda_risk=0.40)
    assert scores[1] > scores[0], f"Strictly superior action 1 ({scores[1]:.2f}) must beat action 0 ({scores[0]:.2f})"

def test_zero_variance_case():
    samples = {
        0: [8.0],
        1: [8.0, 8.0, 8.0]
    }
    scores = compute_robust_q(samples, lambda_risk=0.40)
    assert pytest.approx(scores[0]) == 8.0
    assert pytest.approx(scores[1]) == 8.0
