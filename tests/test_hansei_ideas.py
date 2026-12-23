"""The ideas lab: nothing sees the future, a planted cause is found, and the pass rule cannot be bent."""
import numpy as np
import pandas as pd
import pytest

from scaata.research import baskets as B, ideas


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2010-01-01", periods=1100)
    moves = rng.normal(0, 0.012, (1100, 3))
    macro = pd.DataFrame({"crude": 60 * np.exp(moves[:, 0].cumsum()), "rupee": 60 * np.exp(moves[:, 1].cumsum() / 4),
                          "us10y": 3 + moves[:, 2].cumsum()}, days)
    noise = rng.normal(0.0003, 0.012, (1100, 1)) + rng.normal(0, 0.010, (1100, 14))
    noise[1:, 0] += 0.6 * moves[:-1, 0]                       # the first stock follows crude a day later
    noise[1:, 1] -= 0.6 * moves[:-1, 0]                       # the second moves against it
    return pd.DataFrame(100 * np.exp(noise.cumsum(0)), days, [f"S{i:02d}" for i in range(14)]), macro


@pytest.mark.parametrize("cut", [700, 903])
def test_no_input_sees_the_future(world, cut):
    px, macro = world
    whole, part = ideas.inputs(px, macro), ideas.inputs(px.iloc[:cut], macro.iloc[:cut])
    assert set(whole) == {k for k, (kind, _) in ideas.IDEAS.items() if kind == "input" and k != "everything"}
    for name in whole:
        pd.testing.assert_frame_equal(whole[name].iloc[:cut], part[name], check_freq=False, obj=name)
        assert whole[name].abs().max().max() <= 1 + 1e-9


def test_overseas_prices_are_used_a_session_late(world):
    px, macro = world
    changed = macro.copy()
    changed.iloc[900:] *= 1.5
    before, after = ideas.inputs(px, macro)["macro_pull"], ideas.inputs(px, changed)["macro_pull"]
    pd.testing.assert_frame_equal(before.iloc[:901], after.iloc[:901])
    assert not before.iloc[901].equals(after.iloc[901])


def test_a_planted_link_to_crude_is_measured(world):
    px, macro = world
    expected, actual = ideas.macro_expected(px, macro)
    fit = expected.corrwith(actual)
    assert fit["S00"] > 0.3 and fit["S01"] > 0.3


@pytest.mark.parametrize("name", list(ideas.IDEAS))
def test_every_idea_replays_without_the_future(world, name):
    px, macro = world
    px = px.rename(columns=dict(zip(px.columns, px.columns)))
    books = np.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
    cut = 1000
    whole, part = ideas.curve(name, px, macro, books), ideas.curve(name, px.iloc[:cut], macro.iloc[:cut], books)
    np.testing.assert_allclose(whole["curve"][:cut], part["curve"], rtol=1e-10)
    assert whole["invested"].max() <= 1 + 1e-9                # never borrows


def test_tilt_and_rotate_sizes(world):
    px, _ = world
    books = np.array([[0, 1, 2, 3, 4]])
    live = B.equal_trust_score(B.views(px))
    tilt, rotate = (ideas._targets(n, px, books, live) for n in ("tilt", "rotate"))
    np.testing.assert_allclose(tilt.sum(axis=2), 5)
    assert rotate.max() <= 1.5 and rotate.sum(axis=2).max() <= 5 + 1e-9


def test_holm_and_the_verdict():
    assert ideas.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    good = {"vs_live": {"p": 0.0, "sharpe": 0.1, "sharpe_low": 0.01, "growth": 0.01}, "owner": {"sharpe_vs_live": 0.1}}
    flat = {"vs_live": {"p": 0.5, "sharpe": 0.0, "sharpe_low": -0.1, "growth": 0.01}, "owner": {"sharpe_vs_live": 0.1}}
    measured = {k: {"choose": good if k == "tilt" else flat, "check": good if k == "tilt" else flat} for k in ideas.IDEAS}
    verdict = ideas.judge(measured)
    assert [k for k, v in verdict.items() if v["passed"]] == ["tilt"]


def test_the_plan_cannot_be_rewritten(tmp_path, monkeypatch):
    monkeypatch.setattr(ideas, "PLAN_PATH", tmp_path / "plan.json")
    monkeypatch.setattr(ideas, "RESULTS_PATH", tmp_path / "out.json")
    with pytest.raises(FileNotFoundError):
        ideas.run()
    ideas.plan()
    with pytest.raises(FileExistsError):
        ideas.plan()
