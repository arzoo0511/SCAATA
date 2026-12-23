"""The basket lab: one change to HANSEI, tried on many five-stock books at once.

Five stocks give one noisy answer. This replays the brain on a hundred random five-stock books drawn from the
wide universe as well as the owner's five, so a change has to help in general and not just once.

`simulate` is `scaata.agent.backtest.simulate` written for many books at a time, with trust held equal (the
learning on/off test found learning adds nothing measurable). A test checks that it gives the same equity curve
as the real thing. The snapshot holds closes only, so an order decided at one close fills at the *next* close.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scaata.agent import backtest as bt, brain
from scaata.config import INDIA_DP_CHARGE, INDIA_TICKERS, ROOT_DIR
from scaata.live.paper_book import COST_PER_SIDE, MIN_GAIN, MOST_FEE, liquid_yield

SLOT = 2_190.0             # one stock's equal share of the live book on 23 Dec 2026, which sizes the flat fee
FEES = {"before": {"sell_fee": INDIA_DP_CHARGE / SLOT},                          # sells whenever the brain asks
        "now": {"sell_fee": INDIA_DP_CHARGE / SLOT, "min_sale": INDIA_DP_CHARGE / SLOT / MOST_FEE}}   # skips dear sales
START = "2007-01-01"
SEEDS, PER_SEED, SIZE = 5, 20, 5
BLOCK = 60                 # sessions per bootstrap block
DRAWS = 2000
NEVER = -10**9
CONTROL_PATH = ROOT_DIR / "research" / "basket_control.json"
CONTROL_SPANS = {"2007-2019": ("2007-01-01", "2019-12-31"), "2020 on": ("2020-01-01", None), "all": (START, None)}


def panel() -> pd.DataFrame:
    """Closes of every stock listed since early 2006, on shared sessions. Survivors only: see the module's users."""
    from scaata.universe import data

    raw = pd.read_csv(data.SNAPSHOT, index_col=0, parse_dates=True).sort_index()
    px = raw.loc[raw.notna().mean(axis=1) > 0.3]
    full = [c for c in px.columns if px.loc["2006-02-01":, c].notna().mean() > 0.99]
    return px[sorted(set(full) | set(INDIA_TICKERS))].ffill().dropna()


def draw(columns: list[str], seeds: int = SEEDS, per_seed: int = PER_SEED) -> np.ndarray:
    """Random books as column positions, one row per book."""
    return np.array([np.sort(rng.choice(len(columns), SIZE, replace=False))
                     for rng in map(np.random.default_rng, range(seeds)) for _ in range(per_seed)])


def views(closes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three price advisors for every day and stock at once; the same formulas as `scaata.agent.advisors`."""
    returns = closes.pct_change()
    swing = returns.rolling(20).std()
    ratio = swing / swing.rolling(252).median()
    enough = returns.notna().cumsum() >= 252
    return {
        "trend": np.tanh((closes / closes.rolling(200).mean() - 1) / 0.08).fillna(0.0).round(3),
        "volatility": (-np.tanh((ratio - 1.2).clip(lower=0) / 0.5)).where(enough, 0.0).fillna(0.0).round(3),
        "momentum": np.tanh((closes.shift(21) / closes.shift(126) - 1) / 0.15).fillna(0.0).round(3),
    }


def equal_trust_score(by_advisor: dict[str, pd.DataFrame], seats: int = 4) -> pd.DataFrame:
    """The brain's score with equal trust. News holds one of the four seats and is silent in history."""
    return sum(by_advisor.values()) / seats


def simulate(closes: pd.DataFrame, books: np.ndarray, score: pd.DataFrame, start: str = START, end: str | None = None,
             opens: pd.DataFrame | None = None, no_borrowing: bool = True, act_threshold: float = brain.ACT_THRESHOLD,
             min_hold_days: int = brain.MIN_HOLD_DAYS, lots: np.ndarray | None = None, rounding: str = "floor",
             target: np.ndarray | None = None, floor: float = 0.0, cash_rate: pd.Series | None = None,
             sell_fee: float = 0.0, min_sale: float = 0.0) -> dict:
    """Every book day by day. `score` is turned into a target by the live rule unless `target` (share of an equal
    slot, may exceed 1; every day of `closes` x books x stocks) is given. `lots` is whole shares per slot for each (book, stock); `rounding` how to round.
    `floor` is the brain's own setting: the least of its slot a stock is ever cut to. `cash_rate` is what idle cash pays
    a year, by day; the Indian liquid fund's when not given. `sell_fee` is a flat charge on every sale and `min_sale`
    the smallest sale worth making, both as a share of an equal slot."""
    keep = (closes.index >= pd.Timestamp(start)) & ((closes.index <= pd.Timestamp(end)) if end else True)
    days = closes.index[keep]
    c = closes.values[keep][:, books]                                                    # days x books x stocks
    o = c if opens is None else opens.values[keep][:, books]
    wanted_share = np.clip(1 + 2 * score.values, floor, 1)[keep][:, books] if target is None else target[keep]
    b, n = books.shape
    value, cash = np.zeros((b, n)), np.full(b, bt.START_CASH)
    last, pending = np.full((b, n), NEVER), np.full((b, n), np.nan)
    curve, invested, held = np.empty((len(days), b)), np.empty((len(days), b)), np.empty((len(days), b))
    trades, costs = np.zeros(b), np.zeros(b)
    hold_value = None
    for i, day in enumerate(days):
        if i:
            value = value * (o[i] / c[i - 1])
            rate = liquid_yield(day.year) if cash_rate is None else float(cash_rate.at[day])
            cash = cash * (1 + rate) ** ((day - days[i - 1]).days / 365)
            slot = (cash + value.sum(1))[:, None] / n
            due = np.isfinite(pending)
            goal = np.where(due, slot * np.nan_to_num(pending), value)
            if lots is not None:
                lot = slot / lots
                count = np.floor(goal / lot + (0.5 if rounding == "nearest" else 1e-9))
                have_lots = np.round(value / lot)
                if rounding == "nearest":          # the live book's `worth_trading`
                    exact = goal / lot
                    useful = np.abs(have_lots - exact) - np.abs(count - exact) >= MIN_GAIN
                    count = np.where(useful, count, have_lots)
                delta = np.where(due, np.maximum((count - have_lots) * lot, -value), 0.0)
            else:
                lot, delta = None, goal - value
            if min_sale:
                delta = np.where((delta < 0) & (delta > -min_sale * slot), 0.0, delta)
            if no_borrowing:                                       # sells first, then the smallest buys
                spent = np.zeros((b, n))
                money = cash - np.where(delta < -1e-9, delta - delta * COST_PER_SIDE + sell_fee * slot, 0).sum(1)
                order = np.argsort(np.where(delta > 0, delta, np.inf), axis=1)
                rows = np.arange(b)
                for k in range(n):
                    j = order[:, k]
                    room = np.maximum(money, 0) / (1 + COST_PER_SIDE)
                    if lot is not None:
                        room = np.floor(room / lot[rows, j] + 1e-9) * lot[rows, j]
                    buy = np.where(delta[rows, j] > 0, np.minimum(delta[rows, j], room), 0.0)
                    spent[rows, j] = buy
                    money = money - buy * (1 + COST_PER_SIDE)
                delta = np.where(delta > 0, spent, delta)
            real = due & (np.abs(delta) >= 1e-9) if (no_borrowing or lots is not None) else due
            delta = np.where(real, delta, 0.0)
            fee = np.abs(delta) * COST_PER_SIDE + np.where(delta < 0, sell_fee * slot, 0.0)
            cash, value = cash - (delta + fee).sum(1), value + delta
            costs, trades = costs + fee.sum(1), trades + real.sum(1)
            last[real] = i
            value = value * (c[i] / o[i])
            hold_value = (bt.START_CASH / n * (1 - COST_PER_SIDE) * c[i] / o[i] if hold_value is None
                          else hold_value * c[i] / c[i - 1])
        equity = cash + value.sum(1)
        curve[i], invested[i] = equity, value.sum(1) / equity
        held[i] = bt.START_CASH if hold_value is None else hold_value.sum(1)
        have = value / (equity[:, None] / n)
        aim = wanted_share[i]
        waiting = i - last < min_hold_days
        move = (np.abs(aim - have) >= act_threshold) & ~waiting
        full = np.maximum(aim, 1e-9) if target is not None else 1.0
        drift = ((have > 0) & (aim >= (0.99 if target is None else 1e-9)) & ~waiting
                 & (np.abs(have / full - 1) > brain.DRIFT_LIMIT))
        pending = np.where(move, aim, np.where(drift, full if target is not None else 1.0, np.nan))
    return {"days": days, "curve": curve, "hold": held, "invested": invested, "trades": trades, "costs": costs}


def sharpe(returns: np.ndarray) -> np.ndarray:
    return returns.mean(0) / returns.std(0, ddof=1) * np.sqrt(252)


def cagr(curve: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    return (curve[-1] / curve[0]) ** (365.25 / (days[-1] - days[0]).days) - 1


def worst_fall(curve: np.ndarray) -> np.ndarray:
    return (curve / np.maximum.accumulate(curve, axis=0) - 1).min(0)


def compare(a: np.ndarray, b: np.ndarray, days: pd.DatetimeIndex, draws: int = DRAWS, seed: int = 0) -> dict:
    """Curve set `a` minus curve set `b`, averaged over books. The interval resamples blocks of days, the same
    days for every book: books share the market, so they are not independent witnesses."""
    x, y = a[1:] / a[:-1] - 1, b[1:] / b[:-1] - 1
    t = len(x)
    pieces = int(np.ceil(t / BLOCK))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, t - BLOCK + 1, (draws, pieces))
    # sums per block make each draw a cheap addition instead of a fresh copy of the data
    def sums(z):
        return np.vstack([np.zeros(z.shape[1]), z.cumsum(0)])
    size = pieces * BLOCK

    def resampled(z):
        first, second = sums(z), sums(z * z)
        m = (first[starts + BLOCK] - first[starts]).sum(1) / size
        s = (second[starts + BLOCK] - second[starts]).sum(1) / size
        return m, np.sqrt(s - m * m)
    (mx, sx), (my, sy) = resampled(x), resampled(y)
    ds = ((mx / sx - my / sy) * np.sqrt(252)).mean(1)
    lx, ly = resampled(np.log1p(x))[0], resampled(np.log1p(y))[0]
    dg = ((lx - ly) * 252).mean(1)
    gap = sharpe(x) - sharpe(y)
    return {"sharpe": float(gap.mean()), "sharpe_low": float(np.percentile(ds, 2.5)),
            "sharpe_high": float(np.percentile(ds, 97.5)), "p": float((ds <= 0).mean()),
            "books_better": float((gap > 0).mean()),
            "growth": float(((np.log1p(x) - np.log1p(y)).mean(0) * 252).mean()),
            "growth_low": float(np.percentile(dg, 2.5)), "growth_high": float(np.percentile(dg, 97.5)),
            "p_growth": float((dg <= 0).mean()),
            "worst_fall": float((worst_fall(a) - worst_fall(b)).mean())}


def cash_growth(days: pd.DatetimeIndex) -> np.ndarray:
    """What the liquid fund paid between each session and the one before it."""
    return np.array([0.0] + [(1 + liquid_yield(b.year)) ** ((b - a).days / 365) - 1 for a, b in zip(days[:-1], days[1:])])


def real_costs(px: pd.DataFrame, score: pd.DataFrame) -> dict[str, np.ndarray]:
    """The owner's five as the live book really trades them: whole shares at today's prices and the flat fee on each
    sale. `before` sells whenever the brain asks; `now` skips sales the fee makes too dear."""
    five = np.array([[list(px.columns).index(s) for s in INDIA_TICKERS]])
    lots = SLOT / px[list(INDIA_TICKERS)].iloc[-1].values[None]
    runs = {k: simulate(px, five, score, lots=lots, rounding="nearest", **fees) for k, fees in FEES.items()}
    return {**{k: r["curve"] for k, r in runs.items()}, "holding": runs["now"]["hold"]}


def control(px: pd.DataFrame | None = None, books: np.ndarray | None = None) -> dict:
    """Is HANSEI, paying its flat fee on every sale and skipping the dear ones, better than dull ways of taking less risk? On every book it meets plain holding and a constant mix:
    the same five stocks in equal parts plus cash, at HANSEI's own average share in stocks. That mix is
    rebalanced daily for free, which flatters it. Sharpe is measured over
    what cash pays, because a book that sits in cash would otherwise be credited for the interest."""
    px = panel() if px is None else px
    cols = list(px.columns)
    if books is None:
        books = np.vstack([[cols.index(s) for s in INDIA_TICKERS], draw(cols)])
    score = equal_trust_score(views(px))
    run, before = (simulate(px, books, score, **FEES[k]) for k in ("now", "before"))
    real = real_costs(px, score) if set(INDIA_TICKERS) <= set(cols) else {}
    days, paid = run["days"], cash_growth(run["days"])
    closes = px.loc[days].values
    equal = np.vstack([np.zeros(len(books)), (closes[1:] / closes[:-1] - 1)[:, books].mean(axis=2)])
    spans = {}
    for label, (start, end) in CONTROL_SPANS.items():
        keep = (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end or days[-1]))
        agent, held, share = run["curve"][keep], run["hold"][keep], run["invested"][keep].mean(axis=0)
        mix = np.cumprod(1 + share * equal[keep] + (1 - share) * paid[keep][:, None], axis=0)
        bank = np.cumprod(1 + paid[keep])[:, None]
        growth = {"hansei": cagr(agent, days[keep]), "before": cagr(before["curve"][keep], days[keep]),
                  "holding": cagr(held, days[keep])}
        falls = {k: worst_fall(v) for k, v in (("hansei", agent), ("mix", mix), ("holding", held))}
        spans[label] = {
            "vs_mix": compare((agent / bank)[:, 1:], (mix / bank)[:, 1:], days[keep]),
            "vs_holding": compare((agent / bank)[:, 1:], (held / bank)[:, 1:], days[keep]),
            "growth": {k: float(v[1:].mean()) for k, v in growth.items()},
            "owner_growth": {k: float(v[0]) for k, v in growth.items()},
            "owner_real": {k: {"growth": float(cagr(v[keep], days[keep])[0]), "worst_fall": float(worst_fall(v[keep])[0])}
                           for k, v in real.items()},
            "worst_fall": {k: float(v[1:].mean()) for k, v in falls.items()},
            "owner_worst_fall": {k: float(v[0]) for k, v in falls.items()},
            "books_with_smaller_fall_than_mix": float((falls["hansei"] > falls["mix"])[1:].mean()),
            "invested": float(share[1:].mean())}
    return {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "books": len(books) - 1,
            "stocks": len(cols), "through": str(days[-1].date()), "spans": spans}


def write_control() -> dict:
    out = control()
    CONTROL_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
