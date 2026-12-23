"""Unit tests for policy.py edge cases."""
import numpy as np
import pandas as pd
from policy import choose, evaluate, tune


def _make_day(rows, day=1):
    """Build a synthetic 1,000-row day so budget=k corresponds to k slots."""
    n = 1000
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "day": np.full(n, day, dtype=int),
            "y": np.zeros(n, dtype=int),
            "amount": np.full(n, 10.0),
            "p": np.zeros(n, dtype=float),
        }
    )
    for idx, values in rows.items():
        for col, val in values.items():
            df.loc[idx, col] = val
    return df


def test_choose_none_selects_nothing():
    df = _make_day({0: {"y": 1, "amount": 500.0, "p": 0.99}})
    pick = choose(df, "none", budget=20)
    assert not pick.any()


def test_choose_zero_budget_selects_nothing():
    df = _make_day({0: {"y": 1, "amount": 500.0, "p": 0.99}})
    pick = choose(df, "benefit", budget=0)
    assert not pick.any()


def test_choose_tied_scores_breaks_ties_stably():
    df = _make_day(
        {
            0: {"amount": 200.0, "p": 0.8},
            1: {"amount": 200.0, "p": 0.8},
            2: {"amount": 200.0, "p": 0.8},
            3: {"amount": 200.0, "p": 0.8},
        }
    )
    pick = choose(df, "probability", budget=2)
    assert pick.sum() == 2
    assert list(np.flatnonzero(pick)) == [0, 1]


def test_choose_benefit_excludes_non_positive_expected_value():
    # Expected benefit = p*a*0.8 - 5 - (1-p)*20
    # Row 0: 0.9 * 100 * 0.8 - 5 - 2 = +65.0 (> 0)
    # Row 1: 0.1 * 100 * 0.8 - 5 - 18 = -15.0 (<= 0)
    df = _make_day(
        {
            0: {"amount": 100.0, "p": 0.9},
            1: {"amount": 100.0, "p": 0.1},
        }
    )
    pick = choose(df, "benefit", budget=5, fee=5, fric=20, recover=0.8)
    assert list(np.flatnonzero(pick)) == [0]


def test_evaluate_zero_alerts_returns_none_precision_and_full_exposure():
    df = pd.DataFrame(
        {
            "day": [1, 1, 1],
            "y": [1, 0, 1],
            "amount": [100.0, 50.0, 25.5],
            "p": [0.9, 0.1, 0.8],
        }
    )
    pick = np.zeros(len(df), dtype=bool)
    res = evaluate(df, pick, fee=5, fric=20, recover=0.8)
    assert res["alerts"] == 0
    assert res["tp"] == 0
    assert res["fp"] == 0
    assert res["precision"] is None
    assert res["recall"] == 0.0
    assert res["dollars"] == 0.0
    assert res["share"] == 0.0
    assert res["cost"] == 125.5


def test_evaluate_original_vs_expanded_cost_equations():
    df = pd.DataFrame(
        {
            "day": [1, 1],
            "y": [1, 0],
            "amount": [200.0, 50.0],
            "p": [0.9, 0.2],
        }
    )
    pick = np.array([True, True])
    # Original: exposure (200) - dollars (200) + fee (5) * fp (1) = 5.0
    orig = evaluate(df, pick, fee=5, original=True)
    assert orig["cost"] == 5.0
    # Expanded: exposure (200) - 0.8*200 + 5*2 + 20*1 = 40 + 10 + 20 = 70.0
    exp = evaluate(df, pick, fee=5, fric=20, recover=0.8, original=False)
    assert exp["cost"] == 70.0


def test_tune_returns_inf_when_no_positive_savings():
    df = pd.DataFrame(
        {
            "y": [0, 0, 0],
            "amount": [100.0, 200.0, 300.0],
        }
    )
    scores = np.array([0.9, 0.5, 0.1])
    assert tune(df, scores, fee=5, fric=20, recover=0.8) == np.inf


def test_tune_selects_optimal_cutoff():
    df = pd.DataFrame(
        {
            "y": [1, 1, 0],
            "amount": [300.0, 100.0, 50.0],
        }
    )
    scores = np.array([0.9, 0.6, 0.2])
    cutoff = tune(df, scores, fee=5, fric=20, recover=0.8)
    assert cutoff == 0.6
