"""The live replay must pass an honest record and catch one that peeked, drifted or was edited."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from scaata.agent import advisors, brain
from scaata.config import INDIA_TICKERS
from scaata.research import live_replay as R

WEIGHTS = {"trend": 0.3, "volatility": 0.2, "momentum": 0.2, "news": 0.3}


def _closes(n: int = 420, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({s: 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.014, n))) for s in INDIA_TICKERS}, index=index)


def _entry(closes: pd.DataFrame, k: int, leak: int = 0) -> dict:
    """A journal entry as the agent would write it on session k. `leak` lets the views see that many later days."""
    decisions = []
    for s in INDIA_TICKERS:
        view = advisors.views(closes[s].iloc[:k + 1 + leak], {"view": 0.2})
        d = brain.decide(s, view, WEIGHTS, 1.0, None).as_dict()
        decisions.append({**d, "views": view})
    return {"session": str(closes.index[k].date()), "decisions": decisions, "weights": dict(WEIGHTS)}


def test_an_honest_record_is_reproduced_exactly():
    closes = _closes()
    journal = [_entry(closes, k) for k in (300, 330, 360, 400)]
    out = R.replay(journal, closes)
    assert out["views_compared"] == 4 * 5 * 3
    assert out["exact"] == out["views_compared"] and out["mismatch_count"] == 0 and out["opinion_flip_count"] == 0
    assert out["scores"]["reproduced"] == out["scores"]["checked"] == 20
    assert out["scores"]["targets_follow"] == 20
    assert "reproduced exactly" in out["verdict"]


def test_views_that_saw_the_future_are_caught():
    closes = _closes()
    journal = [_entry(closes, 340, leak=15)]
    out = R.replay(journal, closes)
    assert out["mismatch_count"] > 0 and out["largest_gap"] > R.TOLERANCE
    assert "differ by more than" in out["verdict"]


def test_a_score_that_does_not_follow_from_its_own_views_is_caught():
    closes = _closes()
    entry = _entry(closes, 340)
    entry["decisions"][2]["score"] += 0.2
    out = R.replay([entry], closes)
    assert out["scores"]["reproduced"] == out["scores"]["checked"] - 1
    assert out["scores"]["failures"][0]["symbol"] == INDIA_TICKERS[2]
    assert "do not follow from" in out["verdict"]


def test_a_view_that_flips_what_the_advisor_said_is_counted_apart_from_a_small_drift():
    closes = _closes()
    entry = _entry(closes, 340)
    view = entry["decisions"][0]["views"]
    drift = copy.deepcopy(entry)
    drift["decisions"][0]["views"]["trend"] = round(view["trend"] + 0.03, 3)
    assert R.replay([drift], closes)["mismatch_count"] == 1 and R.replay([drift], closes)["opinion_flip_count"] == 0
    flipped = copy.deepcopy(entry)
    flipped["decisions"][0]["views"]["trend"] = -view["trend"] if abs(view["trend"]) > 0.1 else 0.9
    out = R.replay([flipped], closes)
    assert out["opinion_flip_count"] == 1


def test_sessions_outside_the_price_file_are_skipped_not_failed():
    closes = _closes()
    entry = _entry(closes, 340)
    entry["session"] = "2030-01-01"
    out = R.replay([entry], closes)
    assert out["sessions_not_in_prices"] == ["2030-01-01"] and out["views_compared"] == 0
    assert "Nothing to compare" in out["verdict"]


def test_prices_revised_since_are_reported():
    closes = _closes()
    day = closes.index[340]
    memory = {"observations": [{"date": str(day.date()), "symbol": INDIA_TICKERS[0], "close": float(closes.at[day, INDIA_TICKERS[0]]) * 1.02},
                               {"date": str(day.date()), "symbol": INDIA_TICKERS[1], "close": float(closes.at[day, INDIA_TICKERS[1]])}]}
    out = R.replay([_entry(closes, 340)], closes, memory)
    assert out["prices"]["compared"] == 2 and out["prices"]["beyond_tolerance"] == 1
    assert "revised" in out["verdict"]


def test_views_built_without_that_days_price_are_named_stale_not_leaked():
    closes = _closes()
    day = str(closes.index[340].date())
    stale = _entry(closes, 339)
    stale["session"] = day                                  # decided on session 340 with prices up to 339
    out = R.replay([stale], closes)
    assert out["stale_stock_days"] == 5 and out["unexplained_stock_days"] == 0
    assert {c["status"] for c in out["cells"]} == {"one_day_old"}
    assert "had not arrived" in out["verdict"]
    leaked = R.replay([_entry(closes, 340, leak=15)], closes)
    assert leaked["unexplained_stock_days"] > 0 and leaked["stale_stock_days"] == 0


def test_every_stock_day_gets_one_cell():
    closes = _closes()
    out = R.replay([_entry(closes, k) for k in (300, 330)], closes)
    assert len(out["cells"]) == 10 and {c["status"] for c in out["cells"]} == {"exact"}
