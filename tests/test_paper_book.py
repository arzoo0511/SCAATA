"""Tests for the India paper book: next-open fills, real costs on both legs,
sleeve limits, and an honest agent-vs-buy-and-hold comparison."""
from datetime import date

import pytest

from scaata.config import INDIA_DP_CHARGE
from scaata.live.paper_book import (
    BUY, COST_PER_SIDE, SELL, execute_pending, mark_to_market, new_book, queue_order, start_benchmark, summary,
)

SYMBOLS = ["A.NS", "B.NS"]
DAY1, DAY2, DAY3 = date(2026, 9, 23), date(2026, 9, 24), date(2026, 9, 25)


def _book():
    return new_book(SYMBOLS, initial_cash=10_000.0)


def test_each_symbol_gets_an_equal_sleeve():
    book = _book()
    assert book["sleeve"] == 5_000.0
    assert book["cash"] == 10_000.0


def test_order_fills_at_the_next_open_not_the_signal_close():
    book = _book()
    queue_order(book, "A.NS", BUY, "signal", DAY1)
    # Nothing is filled on the day the signal was produced...
    assert book["positions"] == {}
    # ...it fills at the next session's open.
    filled = execute_pending(book, {"A.NS": 100.0}, DAY2)

    assert len(filled) == 1
    assert filled[0]["price"] == 100.0
    assert book["positions"]["A.NS"]["qty"] == int(5_000 / (100.0 * (1 + COST_PER_SIDE)))


def test_buy_pays_costs_and_never_exceeds_its_sleeve():
    book = _book()
    queue_order(book, "A.NS", BUY, "signal", DAY1)
    execute_pending(book, {"A.NS": 100.0}, DAY2)

    position = book["positions"]["A.NS"]
    spent = 10_000.0 - book["cash"]
    assert spent <= book["sleeve"]
    assert spent == pytest.approx(position["qty"] * 100.0 * (1 + COST_PER_SIDE))


def test_sell_closes_the_position_and_pays_costs():
    book = _book()
    queue_order(book, "A.NS", BUY, "signal", DAY1)
    execute_pending(book, {"A.NS": 100.0}, DAY2)
    cash_after_buy = book["cash"]
    qty = book["positions"]["A.NS"]["qty"]

    queue_order(book, "A.NS", SELL, "signal", DAY2)
    execute_pending(book, {"A.NS": 110.0}, DAY3)

    assert book["positions"] == {}
    assert book["cash"] == pytest.approx(cash_after_buy + qty * 110.0 * (1 - COST_PER_SIDE) - INDIA_DP_CHARGE)


def test_redundant_orders_are_no_ops():
    book = _book()
    queue_order(book, "A.NS", SELL, "nothing held", DAY1)
    assert execute_pending(book, {"A.NS": 100.0}, DAY2) == []  # SELL while flat

    queue_order(book, "A.NS", BUY, "signal", DAY2)
    execute_pending(book, {"A.NS": 100.0}, DAY3)
    queue_order(book, "A.NS", BUY, "again", DAY3)
    assert execute_pending(book, {"A.NS": 100.0}, DAY3) == []  # BUY while already holding


def test_a_newer_signal_replaces_an_unfilled_one():
    book = _book()
    queue_order(book, "A.NS", BUY, "first", DAY1)
    queue_order(book, "A.NS", SELL, "changed mind", DAY1)
    assert [o["action"] for o in book["pending"]] == [SELL]


def test_missing_price_keeps_the_order_queued():
    book = _book()
    queue_order(book, "A.NS", BUY, "signal", DAY1)
    assert execute_pending(book, {"B.NS": 50.0}, DAY2) == []
    assert len(book["pending"]) == 1


def test_benchmark_buys_everything_once_with_the_same_costs():
    book = _book()
    start_benchmark(book, {"A.NS": 100.0, "B.NS": 200.0}, DAY2)
    first = dict(book["benchmark"]["positions"])

    start_benchmark(book, {"A.NS": 999.0, "B.NS": 999.0}, DAY3)  # must not buy again

    assert book["benchmark"]["positions"] == first
    assert set(first) == set(SYMBOLS)
    spent = 10_000.0 - book["benchmark"]["cash"]
    expected = sum(p["qty"] * p["avg_price"] * (1 + COST_PER_SIDE) for p in first.values())
    assert spent == pytest.approx(expected)


def test_marking_twice_in_a_day_does_not_duplicate_history():
    book = _book()
    mark_to_market(book, {"A.NS": 100.0}, DAY2)
    mark_to_market(book, {"A.NS": 101.0}, DAY2)

    assert len(book["equity_history"]) == 1
    assert book["equity_history"][0]["equity"] == 10_000.0  # all cash, nothing held


def test_summary_compares_the_agent_against_buy_and_hold():
    book = _book()
    queue_order(book, "A.NS", BUY, "signal", DAY1)
    execute_pending(book, {"A.NS": 100.0, "B.NS": 100.0}, DAY2)
    start_benchmark(book, {"A.NS": 100.0, "B.NS": 100.0}, DAY2)

    # A doubles, B is flat: the agent holds only A, buy-and-hold holds both.
    mark_to_market(book, {"A.NS": 200.0, "B.NS": 100.0}, DAY3)
    result = summary(book)

    assert result["return"] > 0
    assert result["benchmark_return"] > 0
    assert result["vs_benchmark"] == pytest.approx(result["return"] - result["benchmark_return"])
    assert result["trades"] == 1
    assert result["days"] == 1


def test_benchmark_invests_almost_all_of_the_cash():
    """Whole-share rounding must not leave a big idle cash pile -- that would
    make buy-and-hold an artificially easy bar for the agent to clear."""
    book = _book()
    start_benchmark(book, {"A.NS": 1337.0, "B.NS": 137.0}, DAY2)

    leftover = book["benchmark"]["cash"]
    cheapest = 137.0 * (1 + COST_PER_SIDE)
    assert leftover < cheapest          # nothing affordable is left unbought
    assert leftover / 10_000 < 0.02     # and the drag is small


def test_target_order_buys_up_to_the_target_value():
    from scaata.live.paper_book import queue_target

    book = _book()
    queue_target(book, "A.NS", 3_000.0, "brain", DAY1)
    filled = execute_pending(book, {"A.NS": 100.0}, DAY2)

    assert filled[0]["action"] == BUY
    assert book["positions"]["A.NS"]["qty"] == 30


def test_a_target_is_filled_to_the_nearest_whole_share():
    """₹2,180 at ₹1,350 a share is 1.6 shares: hold two, not one."""
    from scaata.live.paper_book import queue_target, whole_shares

    book = _book()
    queue_target(book, "A.NS", 2_180.0, "brain", DAY1)
    execute_pending(book, {"A.NS": 1_350.0}, DAY2)

    assert book["positions"]["A.NS"]["qty"] == 2
    assert whole_shares(600.0, 1_350.0) == 0 and whole_shares(0.0, 100.0) == 0


def test_sales_fill_before_purchases_whatever_order_they_were_queued_in():
    from scaata.live.paper_book import queue_target

    book = _book()
    queue_target(book, "A.NS", 10_000.0, "all in", DAY1)
    execute_pending(book, {"A.NS": 100.0}, DAY2)
    queue_target(book, "B.NS", 5_000.0, "buy", DAY2)
    queue_target(book, "A.NS", 0.0, "exit", DAY2)
    filled = execute_pending(book, {"A.NS": 100.0, "B.NS": 100.0}, DAY3)

    assert [(t["symbol"], t["action"]) for t in filled] == [("A.NS", SELL), ("B.NS", BUY)]
    assert book["positions"]["B.NS"]["qty"] == 50 and book["cash"] >= 0


def test_target_order_trims_partially_and_keeps_the_rest():
    from scaata.live.paper_book import queue_target

    book = _book()
    queue_target(book, "A.NS", 4_000.0, "brain", DAY1)
    execute_pending(book, {"A.NS": 100.0}, DAY2)
    held = book["positions"]["A.NS"]["qty"]

    queue_target(book, "A.NS", 2_000.0, "trim", DAY2)
    filled = execute_pending(book, {"A.NS": 100.0}, DAY3)

    assert filled[0]["action"] == SELL
    assert 0 < book["positions"]["A.NS"]["qty"] < held


def test_target_of_zero_exits_completely():
    from scaata.live.paper_book import queue_target

    book = _book()
    queue_target(book, "A.NS", 2_000.0, "brain", DAY1)
    execute_pending(book, {"A.NS": 100.0}, DAY2)
    queue_target(book, "A.NS", 0.0, "exit", DAY2)
    execute_pending(book, {"A.NS": 90.0}, DAY3)

    assert "A.NS" not in book["positions"]


def test_target_buy_never_spends_more_cash_than_the_book_has():
    from scaata.live.paper_book import queue_target

    book = _book()
    queue_target(book, "A.NS", 50_000.0, "too big", DAY1)
    execute_pending(book, {"A.NS": 100.0}, DAY2)

    assert book["cash"] >= 0


def _held_since_day1(qty=6):
    book = _book()
    book["positions"] = {"A.NS": {"qty": qty, "avg_price": 100.0}}
    book["trades"] = [{"date": DAY1.isoformat(), "symbol": "A.NS", "action": BUY, "qty": qty}]
    book["cash"] = 1_000.0
    book["benchmark"].update(started=True, started_on=DAY1.isoformat(), cash=50.0,
                             positions={"A.NS": {"qty": 7, "avg_price": 100.0}})
    return book


def test_a_dividend_is_paid_once_to_both_legs_on_the_shares_held_before_it():
    from scaata.live.paper_book import apply_corporate_actions

    book = _held_since_day1()
    book["trades"].append({"date": DAY2.isoformat(), "symbol": "A.NS", "action": BUY, "qty": 4})   # too late for it
    book["positions"]["A.NS"]["qty"] += 4
    paid = [{"symbol": "A.NS", "date": DAY2.isoformat(), "kind": "dividend", "amount": 7.0}]
    for _ in range(2):
        apply_corporate_actions(book, paid, {}, DAY3)
    assert book["cash"] == pytest.approx(1_042.0) and book["benchmark"]["cash"] == pytest.approx(99.0)


def test_actions_before_the_start_or_after_today_are_left_alone():
    from scaata.live.paper_book import apply_corporate_actions

    book = _held_since_day1()
    both = [{"symbol": "A.NS", "date": d.isoformat(), "kind": "dividend", "amount": 7.0} for d in (DAY1, DAY3)]
    assert apply_corporate_actions(book, both, {}, DAY2) == [] and book["cash"] == 1_000.0


def test_a_split_leaves_both_legs_worth_the_same():
    from scaata.live.paper_book import apply_corporate_actions

    book = _held_since_day1(qty=5)
    split = [{"symbol": "A.NS", "date": DAY2.isoformat(), "kind": "split", "ratio": 1.5}]
    assert apply_corporate_actions(book, split, {}, DAY2) == []          # no price yet: it waits
    apply_corporate_actions(book, split, {"A.NS": 80.0}, DAY2)
    assert book["positions"]["A.NS"]["qty"] == 7                         # 7.5, the half paid in cash
    assert book["cash"] + 7 * 80 == pytest.approx(1_000 + 5 * 120)
    assert book["benchmark"]["cash"] + 10 * 80 == pytest.approx(50 + 7 * 120)


def test_an_order_must_bring_a_holding_usefully_closer():
    from scaata.live.paper_book import worth_trading

    assert worth_trading(1_600.0, 1_000.0, 1) and worth_trading(0.0, 1_000.0, 2)
    assert not worth_trading(1_520.0, 1_000.0, 1) and not worth_trading(1_480.0, 1_000.0, 2)   # no ping-pong


def test_the_smallest_purchase_fills_first_when_cash_is_short():
    from scaata.live.paper_book import queue_target

    book = _book()
    queue_target(book, "A.NS", 9_000.0, "big", DAY1)
    queue_target(book, "B.NS", 3_000.0, "small", DAY1)
    execute_pending(book, {"A.NS": 100.0, "B.NS": 100.0}, DAY2)
    assert book["positions"]["B.NS"]["qty"] == 30 and book["positions"]["A.NS"]["qty"] < 90
