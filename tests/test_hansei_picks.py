"""Choosing what to own: arithmetic checked against a plain loop, no future, no borrowing, a rule that cannot be bent."""
import numpy as np
import pandas as pd
import pytest

from scaata.live.paper_book import COST_PER_SIDE, liquid_yield
from scaata.research import picks


@pytest.fixture(scope="module")
def px():
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2010-01-01", periods=900)
    r = rng.normal(0.0003, 0.012, (900, 1)) + rng.normal(np.linspace(-6e-4, 6e-4, 20), 0.012, (900, 20))
    return pd.DataFrame(100 * np.exp(r.cumsum(0)), days, [f"S{i:02d}" for i in range(20)])


def test_halves_are_halves_and_repeat():
    m = picks.halves(20, 7)
    assert (m.sum(1) == 10).all() and (m == picks.halves(20, 7)).all() and not (m[0] == m[1]).all()


def test_chosen_takes_the_strongest_members_only():
    strength = np.array([[5.0, 4.0, 3.0, np.nan, 1.0, 0.0]])
    member = np.array([[False, True, True, True, True, True], [True, True, False, False, True, True]])
    got = picks.chosen(strength, member, 0.4)
    assert got.sum(1).tolist() == [2, 2]
    assert got[0].nonzero()[0].tolist() == [1, 2] and got[1].nonzero()[0].tolist() == [0, 1]


@pytest.mark.parametrize("pick,guard", [(True, False), (True, True), (False, True), (False, False)])
def test_no_future_and_no_borrowing(px, pick, guard):
    member = picks.halves(20, 4)
    whole, part = (picks.simulate(p, member, pick, guard, "2011-06-01") for p in (px, px.iloc[:700]))
    np.testing.assert_allclose(whole["curve"][:len(part["curve"])], part["curve"], rtol=1e-10)
    assert whole["invested"].max() <= 1 + 1e-9


def test_owning_everything_matches_a_plain_loop(px):
    member = np.ones((1, 20), bool)
    got = picks.simulate(px, member, False, False, "2011-06-01")
    days = got["days"]
    value, cash, goal, curve = np.zeros(20), 1.0, None, []
    for i, day in enumerate(days):
        if i:
            value = value * (px.loc[day].values / px.loc[days[i - 1]].values)
            cash *= (1 + liquid_yield(day.year)) ** ((day - days[i - 1]).days / 365)
            if goal is not None:
                equity = cash + value.sum()
                delta = goal * equity - value
                sold, buys = -delta[delta < 0].sum(), delta[delta > 0].sum()
                can = max(cash + sold * (1 - COST_PER_SIDE), 0) / (1 + COST_PER_SIDE)
                delta[delta > 0] *= min(1, can / buys)
                cash -= delta.sum() + abs(delta).sum() * COST_PER_SIDE
                value, goal = value + delta, None
        curve.append(cash + value.sum())
        if i == 0 or day.month != px.index[px.index.get_loc(day) - 1].month:
            goal = np.full(20, 1 / 20)
    np.testing.assert_allclose(got["curve"][:, 0], curve, rtol=1e-10)


def test_a_planted_drift_is_rewarded(px):
    member = picks.halves(20, 10)
    strong, everything = (picks.simulate(px, member, p, False, "2011-02-01")["curve"][-1].mean() for p in (True, False))
    assert strong > everything


def test_the_verdict_needs_every_check():
    good = {"p": 0.0, "sharpe": 0.2, "sharpe_low": 0.01, "growth": 0.01}
    poor = {**good, "sharpe_low": -0.01}
    measured = {k: {"choose": {"vs_everything": good}, "check": {"vs_everything": good if k == "all_guarded" else poor}}
                for k in picks.RULES}
    assert [k for k, v in picks.judge(measured).items() if v["passed"]] == ["all_guarded"]


def test_the_plan_cannot_be_rewritten(tmp_path, monkeypatch):
    monkeypatch.setattr(picks, "PLAN_PATH", tmp_path / "plan.json")
    with pytest.raises(FileNotFoundError):
        picks.run()
    picks.plan()
    with pytest.raises(FileExistsError):
        picks.plan()
