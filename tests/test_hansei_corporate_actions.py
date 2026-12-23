"""A split, dividend or demerger must never look like a gain or a loss, however late or oddly Yahoo reports it."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from scaata.agent import memory as mem
from scaata.agent.daily import run_day
from scaata.config import INDIA_TICKERS
from scaata.live import corporate_actions as corp
from scaata.live.paper_book import load_book

QUIET = lambda symbol, on: {"signal": {"view": 0.0, "score": 0.0, "strength": 0.0, "material_count": 0}, "headlines": []}
DAYS = pd.bdate_range("2025-01-01", periods=320)
FIRST = 299                    # the first session HANSEI trades
EX = 306                       # the session an event falls on
ITC = "ITC.NS"


def yahoo(upto, split=None, dividend=None, cut=None, listed=True, restated=True):
    """What Yahoo serves after session `upto`. True prices rise calmly; `split` (ratio), `dividend` (rupees a share)
    and `cut` (a demerger: share of the price lost, never listed) fall on session EX."""
    rng, frames = np.random.default_rng(1), []
    happened = upto >= EX
    for i, symbol in enumerate(INDIA_TICKERS):
        steps = rng.normal(0.001, 0.004, len(DAYS))
        true = (100 + 20 * i) * np.cumprod(1 + steps)          # what a holder's one original share is worth, events aside
        close, adj = true.copy(), true.copy()
        splits, paid = np.zeros(len(DAYS)), np.zeros(len(DAYS))
        if symbol == ITC and happened:
            if split:
                close[EX:] /= split
                if restated:
                    close[:EX] /= split
                adj = close.copy()
                splits[EX] = split * listed
            if dividend:
                keep = 1 - dividend / close[EX - 1]
                close[EX:] *= keep
                adj = close.copy()
                adj[:EX] *= keep
                paid[EX] = dividend
            if cut:
                close *= 1 - cut                               # Yahoo quietly rewrites the past as well
                adj = close.copy()
        f = pd.DataFrame({"Open": adj * 0.999, "High": adj * 1.01, "Low": adj * 0.99, "Close": adj, "RawClose": close,
                          "Volume": 1e6, "Dividends": paid, "Stock Splits": splits, "Ticker": symbol}, index=DAYS)
        frames.append(f.iloc[:upto + 1])
    raw = pd.concat(frames)
    raw.index.name = "Date"
    return raw


@pytest.fixture
def paths(tmp_path):
    return {f"{k}_path": tmp_path / f"{k}.json" for k in ("book", "memory", "journal")}


def play(paths, sessions, late=0, manual=None, **event):
    """Runs the real daily code on each session. For the first `late` sessions from EX on, the event is not listed."""
    for k in sessions:
        listed = not (EX <= k < EX + late)
        raw = yahoo(k, listed=listed, **event)
        actions = corp.read(raw) + (manual or [])
        run_day(DAYS[k].date(), prices=raw, news_fn=QUIET, actions=actions, **paths)
    book = load_book(paths["book_path"])
    return book, mem.load_memory(paths["memory_path"])


def worth(book):
    return book["equity_history"][-1]["equity"], book["equity_history"][-1]["benchmark_equity"]


ALL = range(FIRST, FIRST + 14)


@pytest.fixture
def quiet_year(tmp_path):
    book, _ = play({f"{k}_path": tmp_path / f"q_{k}.json" for k in ("book", "memory", "journal")}, ALL)
    return worth(book)


def test_a_split_on_time_changes_nothing(paths, quiet_year):
    book, memory = play(paths, ALL, split=2.0)
    assert worth(book) == pytest.approx(quiet_year, rel=0.01)
    closes = [o["close"] for o in memory["observations"] if o["symbol"] == ITC]
    assert max(closes) / min(closes) < 1.1


@pytest.mark.parametrize("sessions", [
    [*range(FIRST, EX - 2), EX + 3, EX + 4],                 # five sessions missed, the split in the middle of them
    [FIRST, FIRST + 1, EX, EX + 1],                          # an order was still waiting when the gap began
    [*range(FIRST, EX), EX + 1]])
def test_catching_up_across_a_split_gives_the_same_book_as_never_missing_a_day(paths, tmp_path, sessions):
    caught, seen = play(paths, sessions, split=2.0)
    daily, lived = play({f"{k}_path": tmp_path / f"d_{k}.json" for k in ("book", "memory", "journal")},
                        range(FIRST, sessions[-1] + 1), split=2.0)
    assert [(h["date"], h["equity"], h["benchmark_equity"]) for h in caught["equity_history"]] == \
           [(h["date"], pytest.approx(h["equity"]), pytest.approx(h["benchmark_equity"])) for h in daily["equity_history"]]
    assert [o["close"] for o in seen["observations"]] == pytest.approx([o["close"] for o in lived["observations"]])


def test_an_unlisted_split_stops_the_run_and_saves_nothing(paths):
    play(paths, range(FIRST, EX), split=2.0)
    before = {p: p.read_bytes() for p in paths.values()}
    for restated in (True, False):                           # with the past rewritten, or only the day's price halved
        raw = yahoo(EX, split=2.0, listed=False, restated=restated)
        with pytest.raises(corp.UnexplainedPrices, match="ITC"):
            run_day(DAYS[EX].date(), prices=raw, news_fn=QUIET, **paths)
    assert before == {p: p.read_bytes() for p in paths.values()}


def test_once_the_split_is_listed_the_stopped_run_recovers(paths, quiet_year):
    play(paths, range(FIRST, EX), split=2.0)
    book, _ = play(paths, range(EX + 2, ALL[-1] + 1), split=2.0)
    assert worth(book) == pytest.approx(quiet_year, rel=0.01)


def test_shares_bought_after_a_split_are_not_multiplied_when_it_is_seen_late():
    from scaata.live.paper_book import apply_corporate_actions, new_book

    book = new_book(["A"])
    book["benchmark"].update(started=True, started_on="2026-01-01", positions={"A": {"qty": 5, "avg_price": 400.0}}, cash=8_000.0)
    book.update(cash=7_000.0, positions={"A": {"qty": 10, "avg_price": 300.0}},
                trades=[{"date": "2026-01-02", "symbol": "A", "action": "BUY", "qty": 5},
                        {"date": "2026-01-06", "symbol": "A", "action": "BUY", "qty": 5}])
    apply_corporate_actions(book, [{"symbol": "A", "date": "2026-01-05", "kind": "split", "ratio": 2.0}], {"A": 200.0}, date(2026, 1, 7))
    assert book["positions"]["A"] == {"qty": 15, "avg_price": 200.0} and book["benchmark"]["positions"]["A"]["qty"] == 10


def test_a_dividend_reaches_both_legs_once_and_the_lessons_count_it(paths, quiet_year):
    book, memory = play(paths, ALL, dividend=9.0)
    [event] = book["actions"]
    assert event["paid"] > 0 and event["paid"] % 9 == 0 and event["paid_holding"] % 9 == 0
    assert worth(book) == pytest.approx(quiet_year, rel=0.01)
    lived = {o["date"]: o["close"] for o in memory["observations"] if o["symbol"] == ITC}
    adjusted = corp.as_of(yahoo(ALL[-1], dividend=9.0), [], DAYS[ALL[-1]])[0][ITC]
    assert all(close == pytest.approx(adjusted[pd.Timestamp(d)], rel=1e-6) for d, close in lived.items())


def test_a_dividend_whose_date_yahoo_moves_is_not_paid_twice():
    from scaata.live.paper_book import apply_corporate_actions, new_book

    book = new_book(["A"])
    book["benchmark"].update(started=True, started_on="2026-01-01", positions={"A": {"qty": 7, "avg_price": 1.0}})
    for day in ("2026-02-05", "2026-02-06"):
        apply_corporate_actions(book, [{"symbol": "A", "date": day, "kind": "dividend", "amount": 7.0}], {}, date(2026, 2, 9))
    assert len(book["actions"]) == 1 and book["benchmark"]["to_reinvest"] == 49.0


def test_a_dividend_on_the_day_of_a_bonus_is_paid_as_declared():
    """ICICI, 20 June 2017: Rs 2.50 a share and one new share for every ten. Yahoo lists the dividend as 2.27."""
    raw = pd.DataFrame({"Ticker": "A", "Dividends": [2.272727], "Stock Splits": [1.1]}, index=[pd.Timestamp("2017-06-20")])
    assert {e["kind"]: e.get("amount") for e in corp.read(raw)} == {"split": None, "dividend": pytest.approx(2.5, abs=1e-3)}


def test_a_demerger_stops_the_run_until_a_person_says_what_it_was(paths, quiet_year):
    """ITC gave its holders ITC Hotels in January 2025. Yahoo cut the old prices and listed no event."""
    book, _ = play(paths, range(FIRST, EX), cut=0.04)
    value = yahoo(EX - 1).query("Ticker == @ITC")["RawClose"].iloc[-1] * 0.04
    with pytest.raises(corp.UnexplainedPrices, match=r"-4\.0%"):
        play(paths, [EX], cut=0.04)
    note = [{"symbol": ITC, "date": DAYS[EX].date().isoformat(), "kind": "other", "amount": value}]
    book, _ = play(paths, range(EX + 2, ALL[-1] + 1), cut=0.04, manual=note)       # and the gap is caught up
    assert worth(book) == pytest.approx(quiet_year, rel=0.01)
    assert [h["date"] for h in book["equity_history"]] == [DAYS[k].date().isoformat() for k in ALL]


def test_a_person_can_write_an_event_down(tmp_path):
    path = tmp_path / "events.json"
    path.write_text(json.dumps([{"symbol": ITC, "date": "2025-01-06", "kind": "other", "amount": 27.0}]))
    assert corp.read(yahoo(EX), path)[-1]["amount"] == 27.0


def test_holding_puts_its_dividends_back_into_shares():
    from scaata.live.paper_book import COST_PER_SIDE, new_book, reinvest_for_holding

    book = new_book(["A", "B"])
    book["benchmark"].update(started=True, cash=400.0, to_reinvest=250.0,
                             positions={"A": {"qty": 9, "avg_price": 100.0}, "B": {"qty": 5, "avg_price": 100.0}})
    bought = reinvest_for_holding(book, {"A": 100.0, "B": 100.0}, date(2026, 5, 4))
    assert [t["symbol"] for t in bought] == ["B", "B"] and book["benchmark"]["positions"]["B"]["qty"] == 7
    assert book["benchmark"]["cash"] == pytest.approx(400 - 200 * (1 + COST_PER_SIDE))   # only the dividends are spent


def test_every_sale_pays_the_flat_fee():
    from scaata.config import INDIA_DP_CHARGE
    from scaata.live.paper_book import COST_PER_SIDE, execute_pending, new_book, queue_target

    book = new_book(["A"])
    book["positions"] = {"A": {"qty": 10, "avg_price": 100.0}}
    queue_target(book, "A", 500.0, "trim", date(2026, 5, 4))
    [sale] = execute_pending(book, {"A": 100.0}, date(2026, 5, 5))
    assert sale["cost"] == pytest.approx(500 * COST_PER_SIDE + INDIA_DP_CHARGE, abs=0.01)


def test_a_sale_the_fee_would_eat_is_skipped_and_a_purchase_never_is():
    from scaata.live.paper_book import worth_trading

    assert not worth_trading(1_000.0, 100.0, 20)             # selling 1,000 rupees to pay 15: 1.5%
    assert worth_trading(200.0, 100.0, 20)                   # selling 1,800: 0.9%
    assert worth_trading(2_000.0, 100.0, 15)                 # buying pays no flat fee
    assert worth_trading(100_000.0, 100.0, 1_100)            # on a big book the same trim is cheap
