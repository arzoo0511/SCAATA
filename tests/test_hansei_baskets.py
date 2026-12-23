"""The basket lab must be the real backtest, only faster: same views, same equity curve."""
import numpy as np
import pandas as pd
import pytest

from scaata.agent import advisors, backtest as bt
from scaata.config import INDIA_TICKERS
from scaata.research import baskets


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2017-01-02", periods=900)
    shared = rng.normal(0.0003, 0.010, (900, 1))
    closes = pd.DataFrame(100 * np.exp((shared + rng.normal(0, 0.014, (900, 5))).cumsum(0)), days, list(INDIA_TICKERS))
    opens = closes.shift().fillna(closes) * np.exp(rng.normal(0, 0.004, (900, 5)))
    by_day = bt.precompute_views(closes, "2018-02-01")
    return opens, closes, by_day


def test_views_match_the_live_advisors(market):
    _, closes, by_day = market
    fast = baskets.views(closes)
    for day in list(by_day)[::60]:
        for s in closes.columns:
            for a in ("trend", "volatility", "momentum"):
                assert fast[a].at[day, s] == pytest.approx(by_day[day][s][a], abs=1.1e-3)


@pytest.mark.parametrize("extra", [{}, {"no_borrowing": True}])
def test_equity_curve_matches_the_real_backtest(market, extra):
    opens, closes, by_day = market
    score = pd.DataFrame(0.0, closes.index, closes.columns)
    for day, by_stock in by_day.items():
        score.loc[day] = [sum(0.25 * v for v in by_stock[s].values()) for s in closes.columns]
    real = bt.simulate(opens, closes, by_day, "2018-02-01", None, learning_rate=0, **extra)
    fast = baskets.simulate(closes, np.arange(5)[None], score, "2018-02-01", opens=opens,
                            no_borrowing=extra.get("no_borrowing", False))
    assert len(real["trades"]) > 20
    np.testing.assert_allclose(fast["curve"][:, 0], real["curve"], rtol=1e-9)
    np.testing.assert_allclose(fast["hold"][:, 0], real["bh_curve"], rtol=1e-9)
    assert fast["trades"][0] == len(real["trades"])


def test_whole_share_book_matches_the_real_backtest(market):
    opens, closes, by_day = market
    lots = {s: k for s, k in zip(closes.columns, (1.5, 2.3, 7.1, 14.6, 6.4))}
    score = pd.DataFrame(0.0, closes.index, closes.columns)
    for day, by_stock in by_day.items():
        score.loc[day] = [sum(0.25 * v for v in by_stock[s].values()) for s in closes.columns]
    real = bt.simulate(opens, closes, by_day, "2018-02-01", None, learning_rate=0, lots_per_slot=lots)
    fast = baskets.simulate(closes, np.arange(5)[None], score, "2018-02-01", opens=opens, no_borrowing=False,
                            lots=np.array([list(lots.values())]))
    np.testing.assert_allclose(fast["curve"][:, 0], real["curve"], rtol=1e-9)


def test_later_prices_never_change_an_earlier_result(market):
    _, closes, _ = market
    cut = closes.index[600]
    whole, part = (baskets.simulate(c, np.arange(5)[None], baskets.equal_trust_score(baskets.views(c)), "2018-02-01",
                                    str(cut.date())) for c in (closes, closes.loc[:cut]))
    np.testing.assert_allclose(whole["curve"], part["curve"], rtol=1e-12)


def test_compare_finds_nothing_between_twins_and_something_in_a_planted_edge(market):
    _, closes, _ = market
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2010-01-01", periods=2000)
    base = np.exp(rng.normal(0.0002, 0.01, (2000, 8)).cumsum(0))
    same = baskets.compare(base, base, days)
    assert same["sharpe"] == 0 and same["sharpe_low"] == 0
    better = baskets.compare(base * np.exp(0.0002 * np.arange(2000))[:, None], base, days)
    assert better["sharpe_low"] > 0 and better["p"] < 0.01


def test_the_control_credits_nothing_to_a_book_that_only_holds_cash_and_stock(market, monkeypatch):
    """A rule that always holds everything is the mix itself, so the comparison must come out near zero."""
    _, closes, _ = market
    monkeypatch.setattr(baskets, "CONTROL_SPANS", {"all": ("2018-02-01", None)})
    monkeypatch.setattr(baskets, "START", "2018-02-01")
    monkeypatch.setattr(baskets, "equal_trust_score", lambda v: v["trend"] * 0)
    monkeypatch.setattr(baskets, "FEES", {"before": {}, "now": {}})      # the mix pays no fee, so neither may the rule
    out = baskets.control(closes, np.array([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]]))["spans"]["all"]
    # trimming a stock that ran ahead leaves a little cash behind, as it does live
    assert out["invested"] > 0.97 and abs(out["vs_mix"]["sharpe"]) < 0.05


def test_nearest_rounding_uses_the_live_books_own_rule(market):
    """Wanting 1.52 shares while holding one is not worth a trade; wanting 1.6 is."""
    _, closes, _ = market
    flat = closes * 0 + 100.0
    for per_slot, held in ((1.45, 1), (1.6, 2)):
        out = baskets.simulate(flat, np.arange(5)[None], flat * 0 + 1, "2018-02-01", rounding="nearest",
                               lots=np.full((1, 5), per_slot), cash_rate=pd.Series(0.0, flat.index))
        assert out["invested"][3, 0] == pytest.approx(min(held / per_slot, 1), abs=0.45)
        assert out["trades"][0] <= 5                      # it settles; it never flips back and forth
