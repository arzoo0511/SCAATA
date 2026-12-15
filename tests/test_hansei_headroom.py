"""The headroom study must find a planted skill, stay quiet on noise, and keep its own arithmetic straight."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scaata.agent.memory import MIN_WEIGHT
from scaata.config import INDIA_TICKERS
from scaata.research import headroom as H
from scaata.research import learners as L


def _world(skill: float, n_days: int = 1200, seed: int = 0):
    """Three advisors. `trend` points the right way with probability 0.5 + skill; the others are noise."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2017-01-02", periods=n_days)     # runs past 2020, so both spans have days
    closes = pd.DataFrame({s: 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, n_days))) for s in INDIA_TICKERS},
                          index=index)
    future = closes.shift(-20) / closes - 1
    views = {}
    for day in index:
        views[day] = {}
        for s in INDIA_TICKERS:
            f = future.at[day, s]
            sign = np.sign(f) if np.isfinite(f) else 0.0
            right = 1 if rng.random() < 0.5 + skill else -1
            views[day][s] = {"trend": 0.5 * sign * right, "volatility": float(rng.uniform(-0.4, 0.4)),
                             "momentum": float(rng.uniform(-0.4, 0.4)), "news": 0.0}
    return L.build_arrays(views, closes)


def test_grid_mixes_are_distributions_inside_the_floor():
    g = H.grid_mixes(3, step=0.05)
    assert g.shape[1] == 3 and np.allclose(g.sum(axis=1), 1.0) and g.min() >= MIN_WEIGHT - 1e-12
    assert len({tuple(np.round(r, 4)) for r in g}) == len(g)
    assert len(g) == 171                                  # 17 units shared among 3 advisors: C(19, 2)
    r = H.random_mixes(3, 50)
    assert np.allclose(r.sum(axis=1), 1.0) and r.min() >= MIN_WEIGHT - 1e-12


def test_payoff_is_the_sign_of_the_view_times_what_happened():
    views = np.zeros((3, 2, 1))
    views[:, 0, 0] = [0.5, -0.5, 0.01]                    # stock 0: long, short, silent
    fwd = np.array([[0.10, 0.02], [0.10, 0.02], [0.10, 0.02]])
    arrays = {"views": views, "fwd": fwd, "advisors": ["trend"], "days": pd.bdate_range("2020-01-01", periods=3)}
    pay, _ = H.mix_scores(arrays, np.array([[1.0]]), [0])
    assert pay[0] == pytest.approx([0.05, -0.05, 0.0])    # averaged over the two stocks; stock 1 is silent


def test_a_planted_skill_is_found_and_beats_luck():
    arrays = _world(skill=0.25)
    result = H.study(arrays, shifts=30, random_draws=300)
    best = result["spans"]["all"]["best_mix_in_hindsight"]
    assert best["weights"]["trend"] == max(best["weights"].values())
    assert best["headroom_over_equal"] > best["luck_headroom_95th"]
    assert best["p_against_luck"] < 0.1
    assert result["spans"]["all"]["single_advisors"]["best"] == "trend"
    for name, row in result["spans"].items():     # a ceiling cannot sit below one of the choices it contains
        assert row["best_mix_in_hindsight"]["payoff"] >= row["single_advisors"]["best_payoff"] - 1e-9, name
    assert result["spans"]["all"]["random_mixes"]["equal_beats"] < 0.9
    pick = result["tune_pick"]
    assert pick["holdout_minus_equal"]["mean"] > 0, "a mix chosen on the early years should still win later"
    assert np.isfinite(pick["holdout_payoff"]) and np.isfinite(pick["equal_holdout_payoff"])


def test_with_no_skill_the_best_mix_is_no_better_than_luck():
    arrays = _world(skill=0.0, seed=3)
    result = H.study(arrays, shifts=30, random_draws=300)
    best = result["spans"]["all"]["best_mix_in_hindsight"]
    assert best["p_against_luck"] > 0.05
    assert "no more than luck" in H.sentence(result)


def test_the_study_never_lets_the_live_learner_see_the_news_advisor():
    arrays = _world(skill=0.2)
    result = H.study(arrays, shifts=5, random_draws=50)
    assert result["advisors"] == ["trend", "volatility", "momentum"]
    assert set(result["spans"]["all"]["best_mix_in_hindsight"]["weights"]) == set(result["advisors"])
