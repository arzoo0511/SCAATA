"""The money test: the brain's own floor, growth arithmetic, no future, and a rule that cannot be bent."""
import numpy as np
import pandas as pd
import pytest

from scaata.agent import backtest as bt
from scaata.config import INDIA_TICKERS
from scaata.research import baskets as B, money


@pytest.fixture(scope="module")
def px():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2017-01-02", periods=900)
    return pd.DataFrame(100 * np.exp((rng.normal(0.0002, 0.010, (900, 1)) + rng.normal(0, 0.014, (900, 5))).cumsum(0)),
                        days, list(INDIA_TICKERS))


def test_the_floor_is_the_live_brains_own_floor(px):
    by_day = bt.precompute_views(px, "2018-02-01")
    score = pd.DataFrame(0.0, px.index, px.columns)
    for day, by_stock in by_day.items():
        score.loc[day] = [sum(0.25 * v for v in by_stock[s].values()) for s in px.columns]
    real = bt.simulate(px, px, by_day, "2018-02-01", None, learning_rate=0, floor=0.5, no_borrowing=True)
    fast = B.simulate(px, np.arange(5)[None], score, "2018-02-01", floor=0.5)
    np.testing.assert_allclose(fast["curve"][:, 0], real["curve"], rtol=1e-9)


@pytest.mark.parametrize("name", ["live", *money.RULES])
def test_no_rule_sees_the_future_or_borrows(px, name):
    cash = pd.Series(0.03, px.index)
    books = np.arange(5)[None]
    whole = money.replay(name, px, cash, "2018-02-01", books)
    part = money.replay(name, px.iloc[:700], cash.iloc[:700], "2018-02-01", books)
    np.testing.assert_allclose(whole["curve"][:len(part["curve"])], part["curve"], rtol=1e-10)
    assert whole["invested"].max() <= 1 + 1e-9


def test_cash_pays_the_rate_it_is_given(px):
    out = B.simulate(px, np.arange(5)[None], px * 0 - 1, "2018-02-01", cash_rate=pd.Series(0.10, px.index))
    years = (out["days"][-1] - out["days"][0]).days / 365
    assert out["curve"][-1, 0] == pytest.approx(10_000 * 1.10 ** years)


def test_growth_test_recovers_a_planted_gap():
    days = pd.bdate_range("2000-01-03", periods=5000)
    rng = np.random.default_rng(0)
    base = np.exp(rng.normal(0.0002, 0.01, (5000, 4)).cumsum(0))
    ahead = base * np.exp(0.03 / 252 * np.arange(5000) + rng.normal(0, 0.001, 5000).cumsum())[:, None]
    found = money.growth_test(money.weekly_gap(ahead, base, days))
    assert found["low"] < 0.03 < found["high"] and found["p"] < 0.05


def test_the_verdict_needs_every_market():
    cell = lambda g, kept: {"holding": {"gap": g}, "live": {"gap": g}, "protection_kept": kept}   # noqa: E731
    by_set = {"a": {"rules": {"floor": cell(1, 0.6), "rebalance": cell(1, 0.1), "tilt": cell(1, 0.6)}},
              "b": {"rules": {"floor": cell(1, 0.6), "rebalance": cell(1, 0.1), "tilt": cell(-1, 0.6)}}}
    sure = {k: {"holding": {"p": 0.001}, "live": {"p": 0.001}} for k in money.RULES}
    v = money.judge(by_set, sure)
    assert v["floor"]["beats_live"] and v["floor"]["beats_holding"]
    assert v["rebalance"]["beats_holding"] and not v["rebalance"]["beats_live"]     # no crash protection left
    assert not v["tilt"]["beats_holding"]


def test_the_plan_comes_first_and_cannot_be_rewritten(tmp_path, monkeypatch):
    monkeypatch.setattr(money, "PLAN_PATH", tmp_path / "plan.json")
    with pytest.raises(FileNotFoundError):
        money.run()
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(FileExistsError):
        money.plan()
