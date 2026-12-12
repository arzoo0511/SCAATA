"""The fixed-mix control must give a book that is only less invested no credit, and credit one that dodges a fall."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scaata.agent import backtest as bt
from scaata.config import INDIA_TICKERS
from scaata.research import mix_control as M

DAYS = list(pd.bdate_range("2021-01-04", periods=9))
MARKET = np.array([0.02, 0.01, -0.10, -0.10, 0.03, 0.04, -0.01, 0.02])      # a sharp fall in the middle


def _run(own_exposure: np.ndarray, cash_rate: float = 0.0) -> dict:
    """A run whose book holds `own_exposure` (one entry per day, day 0 = nothing yet) in the market and the rest
    in cash, built with the same convention the control uses: yesterday's close decides today's exposure."""
    hold = bt.START_CASH * np.concatenate([[1.0], np.cumprod(1 + MARKET)])
    cash = np.zeros(len(MARKET)) + cash_rate
    own = M.mix_curve(MARKET, cash, own_exposure[:-1])
    return {"days": DAYS, "curve": own, "bh_curve": hold, "invested": own_exposure}


@pytest.fixture(autouse=True)
def _no_cash_yield(monkeypatch):
    monkeypatch.setattr(M, "liquid_yield", lambda year: 0.0)


def test_a_book_fully_invested_all_along_is_holding_and_has_no_edge():
    result = M.control(_run(np.ones(9)))
    s = result["split"]["max_drawdown"]
    assert result["lines"]["constant_mix"]["max_drawdown"] == pytest.approx(result["lines"]["holding"]["max_drawdown"])
    assert s["edge_over_holding"] == pytest.approx(0.0, abs=1e-12) and s["left_for_hansei"] == pytest.approx(0.0, abs=1e-12)
    assert "no fall edge" in M.verdict(result)


def test_a_book_that_is_simply_half_invested_gets_its_smaller_fall_from_exposure_alone():
    result = M.control(_run(np.full(9, 0.5)))
    s = result["split"]["max_drawdown"]
    assert s["edge_over_holding"] > 0.05                         # the book fell far less than holding...
    assert s["left_for_hansei"] == pytest.approx(0.0, abs=1e-9)  # ...and a constant mix gets all of it
    assert result["average_exposure"] == pytest.approx(0.5)
    assert "exposure" in M.verdict(result)


def test_a_book_that_steps_aside_before_the_fall_gets_credit_beyond_exposure():
    # day t's return uses exposure[t-1]; the fall is MARKET[2] and MARKET[3], so the book is out on exposure[2], exposure[3]
    exposure = np.array([1, 1, 0, 0, 1, 1, 1, 1, 1], dtype=float)
    result = M.control(_run(exposure))
    s = result["split"]["max_drawdown"]
    assert s["left_for_hansei"] > 0.03, "the dodge is worth far more than the same average exposure would give"
    assert result["lines"]["same_exposure_path"]["max_drawdown"] == pytest.approx(result["lines"]["hansei"]["max_drawdown"])
    assert "for the advisors" in M.verdict(result)


def test_the_split_adds_up_and_the_volatility_matched_mix_never_borrows():
    result = M.control(_run(np.array([0, 0.9, 0.9, 0.4, 0.4, 0.7, 0.7, 1.0, 1.0])))
    for metric, d in result["split"].items():
        assert d["from_exposure_alone"] + d["left_for_hansei"] == pytest.approx(d["edge_over_holding"]), metric
    assert 0.0 <= result["matched_exposure"] <= 1.0


def test_mix_curve_credits_idle_cash_and_starts_at_the_stake():
    curve = M.mix_curve(np.array([0.0, 0.0]), np.array([0.01, 0.01]), 0.0)
    assert curve[0] == bt.START_CASH and curve[-1] == pytest.approx(bt.START_CASH * 1.01 ** 2)


def test_the_real_backtest_reports_how_invested_it_was_each_day():
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2015-01-01", periods=420)
    closes = pd.DataFrame({s: 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(index)))) for s in INDIA_TICKERS},
                          index=index)
    opens = closes.shift().fillna(closes) * (1 + rng.normal(0, 0.002, closes.shape))
    views = bt.precompute_views(closes, str(index[300].date()))
    run = bt.simulate(opens, closes, views, str(index[300].date()), None, no_borrowing=True)
    assert len(run["invested"]) == len(run["curve"])
    assert run["invested"][0] == 0.0 and 0.0 <= run["invested"].max() <= 1.0 + 1e-9
    assert M.control(run)["average_exposure"] == pytest.approx(float(run["invested"].mean()))
