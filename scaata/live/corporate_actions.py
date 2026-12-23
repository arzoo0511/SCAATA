"""Dividends, splits and everything else a company can do to a share price that is not a gain or a loss.

Yahoo rewrites the past when a stock splits: every earlier price is divided as well. A book that keeps its own share
counts and its own old closes has to follow, on the right day and exactly once, or it books money that never existed.
Three rules keep that safe:

1. **Prices and events come from the same download** (`fetch`), so a run can never see one without the other.
2. **A session is replayed at the prices of its own day** (`as_of`). When a missed session is caught up after a split,
   Yahoo has already halved it; the halving is undone until the split's own day is reached.
3. **What cannot be explained stops the run** (`check`). Yahoo sometimes rewrites history without listing any event
   (ITC's demerger of ITC Hotels in January 2025 is one). The closes HANSEI stored must still match Yahoo's; if they do
   not, nothing is saved, the scheduled run fails and GitHub sends an email. A person then adds a line to `MANUAL_PATH`:

       [{"symbol": "ITC.NS", "date": "2025-01-06", "kind": "other", "amount": 27.0, "note": "ITC Hotels demerger"}]

   `date` is the ex-date and `amount` the rupees per share the holder was given (0 if nothing). The value is paid as
   cash to both legs, and the missed sessions are caught up at the next run.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from scaata.config import ROOT_DIR

MANUAL_PATH = ROOT_DIR / "forward_test" / "hansei_corporate_actions.json"
SAME_EVENT_DAYS = 10       # Yahoo sometimes moves an ex-date by a day or two; it is still the same event
MISMATCH = 0.01            # stored closes and Yahoo's agree within 0.2% over all of HANSEI's history
BIG_MOVE = 0.25            # no large NSE stock moves this far in a day without a corporate action
LOOK_BACK = 5              # recent stored closes compared with Yahoo's


class UnexplainedPrices(RuntimeError):
    """Yahoo's prices disagree with what HANSEI saw, and no event on file says why."""


def fetch(symbols: list[str], start: str, end: str, tries: int = 3) -> pd.DataFrame:
    """Daily prices adjusted for dividends and splits, as before, plus `RawClose` (the traded close, split-adjusted
    only) and the day's `Dividends` and `Stock Splits`. A stock that cannot be downloaded stops the run."""
    import yfinance as yf

    frames = []
    for symbol in symbols:
        for attempt in range(1, tries + 1):
            df = yf.download(symbol, start=start, end=end, auto_adjust=False, actions=True, progress=False)
            if len(df):
                break
            time.sleep(5 * attempt)
        else:
            raise RuntimeError(f"no prices for {symbol} after {tries} tries")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        factor = df["Adj Close"] / df["Close"]
        df["RawClose"] = df["Close"]
        for column in ("Open", "High", "Low", "Close"):
            df[column] = df[column] * factor
        df["Ticker"] = symbol
        frames.append(df.drop(columns="Adj Close"))
    raw = pd.concat(frames)
    raw.index.name = "Date"
    return raw


def read(raw: pd.DataFrame, manual_path: Path | None = None) -> list[dict]:
    """Every event in a download, plus any a person has written down. Dividend amounts are as declared: Yahoo divides
    an old dividend by every later split, and by a split on the same day."""
    events = []
    if "Stock Splits" in raw:
        for symbol, table in raw.groupby("Ticker"):
            splits = table.loc[table["Stock Splits"] > 0, "Stock Splits"]
            events += [{"symbol": symbol, "date": d.date().isoformat(), "kind": "split", "ratio": float(r)}
                       for d, r in splits.items()]
            events += [{"symbol": symbol, "date": d.date().isoformat(), "kind": "dividend",
                        "amount": round(float(a * splits[splits.index >= d].prod()), 4)}
                       for d, a in table.loc[table["Dividends"] > 0, "Dividends"].items()]
    if manual_path is not None and manual_path.exists():
        events += json.loads(manual_path.read_text(encoding="utf-8"))
    return events


def same_event(a: dict, b: dict) -> bool:
    size_a, size_b = (e.get("ratio", e.get("amount", 0.0)) for e in (a, b))
    return (a["symbol"] == b["symbol"] and a["kind"] == b["kind"]
            and abs(size_a - size_b) <= 0.002 * max(abs(size_a), abs(size_b))
            and abs((date.fromisoformat(a["date"]) - date.fromisoformat(b["date"])).days) <= SAME_EVENT_DAYS)


def _pivot(raw: pd.DataFrame, column: str) -> pd.DataFrame:
    return raw.reset_index().pivot_table(index="Date", columns="Ticker", values=column).dropna(how="all")


def as_of(raw: pd.DataFrame, events: list[dict], session: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(closes, opens, traded closes) up to `session`, on that day's own price scale: its last close is what the stock
    really traded at, and nothing that happened later is baked in."""
    raw = raw.loc[raw.index <= session]
    closes, opens = _pivot(raw, "Close"), _pivot(raw, "Open")
    traded = _pivot(raw, "RawClose") if "RawClose" in raw else closes.copy()
    day = session.date().isoformat()
    for symbol in closes.columns:
        for e in events:
            if e["symbol"] == symbol and e["kind"] == "split" and e["date"] > day:
                traded[symbol] *= e["ratio"]
        scale = float(traded[symbol].dropna().iloc[-1] / closes[symbol].dropna().iloc[-1])
        if scale != 1:
            closes[symbol] *= scale
            opens[symbol] *= scale
    return closes, opens, traded


def _stored(memory: dict, symbol: str, before: str) -> list[dict]:
    seen = [o for o in memory["observations"] if o["symbol"] == symbol and o["date"] < before]
    return sorted(seen, key=lambda o: o["date"])[-LOOK_BACK:]


def drift(memory: dict, traded: pd.DataFrame, applied: list[dict], symbol: str, session: str) -> float | None:
    """The usual ratio of HANSEI's own recent closes to Yahoo's for the same days; 1 when nothing is unexplained.
    A stored close is reduced by each later dividend (see `restate`), which Yahoo's traded close is not."""
    ratios = []
    for o in _stored(memory, symbol, session):
        t = pd.Timestamp(o["date"])
        price = traded[symbol].get(t) if symbol in traded else None
        if price is None or pd.isna(price):
            continue
        for a in applied:
            if a["symbol"] == symbol and a["kind"] == "dividend" and o["date"] < a["date"] <= session:
                price *= a["factor"]
        ratios.append(o["close"] / price)
    return float(pd.Series(ratios).median()) if ratios else None


def restate(memory: dict, newly_applied: list[dict], traded: pd.DataFrame, applied: list[dict], session: str) -> None:
    """Puts every stored close from before an event on the price scale after it, judged lessons included, so that a
    later close divided by a stored one is always the return a holder really had. Adds `factor` to each event."""
    for e in newly_applied:
        symbol = e["symbol"]
        if e["kind"] == "split":
            e["factor"] = 1 / e["ratio"]
        elif e["kind"] == "dividend":
            before = traded[symbol].loc[traded.index < pd.Timestamp(e["date"])].dropna()
            units = e["amount"]
            for s in applied:
                if s["symbol"] == symbol and s["kind"] == "split" and s["date"] >= e["date"]:
                    units /= s["ratio"]
            e["factor"] = 1 - units / float(before.iloc[-1]) if len(before) else 1.0
        else:
            e["factor"] = 1.0
            ratio = drift(memory, traded, applied, symbol, session)
            e["factor"] = 1 / ratio if ratio else 1.0
        for o in memory["observations"]:
            if o["symbol"] == symbol and o["date"] < e["date"]:
                o["close"] *= e["factor"]


def undo_later(memory: dict, events: list[dict], applied: list[dict], closes, opens, traded, session: str) -> None:
    """Yahoo gives no size for an "other" event, so a session before one is put back on its own scale by matching
    the closes HANSEI stored at the time."""
    for symbol in {e["symbol"] for e in events if e["kind"] == "other" and e["date"] > session}:
        ratio = drift(memory, traded, applied, symbol, session)
        if ratio and abs(ratio - 1) > MISMATCH / 5:
            for frame in (closes, opens, traded):
                frame[symbol] *= ratio


def check(memory: dict, traded: pd.DataFrame, applied: list[dict], session: str) -> None:
    """Raises if Yahoo's prices no longer describe the shares HANSEI thinks it holds."""
    problems = []
    for symbol in traded.columns:
        name = symbol.replace(".NS", "")
        ratio = drift(memory, traded, applied, symbol, session)
        if ratio and abs(ratio - 1) > MISMATCH:
            problems.append(f"{name}: Yahoo's recent closes are {1 / ratio - 1:+.1%} from the ones HANSEI saw")
        closes = traded[symbol].dropna()
        if len(closes) > 1 and closes.index[-1].date().isoformat() == session:
            move = float(closes.iloc[-1] / closes.iloc[-2] - 1)
            explained = any(a["symbol"] == symbol and a["kind"] == "other" and a["date"] == session for a in applied)
            if abs(move) > BIG_MOVE and not explained:
                problems.append(f"{name}: moved {move:+.0%} on {session} with no split listed")
    if problems:
        raise UnexplainedPrices("; ".join(problems) + f". Nothing was saved. Look up the event and add it to "
                                f"{MANUAL_PATH.name} (see scaata/live/corporate_actions.py).")
