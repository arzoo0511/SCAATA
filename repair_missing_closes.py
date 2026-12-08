"""One-off correction for the three sessions that ran without one stock's close.

    python repair_missing_closes.py [repo_root]

On those days the stock was valued at its purchase price in both legs. This
restates the two portfolio values, and the remembered close the advisors will
be judged against. Trades, positions, cash and the decisions made that day are
left as they happened. Safe to run twice; it stops, writing nothing, if a
record is neither the wrong value nor the corrected one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# session: stock, its close that day, the stale close memory kept,
#          (qty, price it was valued at) for HANSEI and for holding, and the two values as recorded
FIXES = {
    "2026-11-30": ("PETRONET.NS", 335.00, 322.35, (6, 285.35), (7, 285.00), (10725.82, 11370.02)),
    "2026-12-01": ("IOC.NS", 143.59, 142.91, (14, 139.45714), (14, 136.50), (10893.67, 11505.29)),
    "2026-12-07": ("PETRONET.NS", 336.90, 345.00, (6, 285.35), (7, 285.00), (10652.87, 11280.60)),
}
KEYS = ("equity", "benchmark_equity")


def _near(a: float, b: float) -> bool:
    return abs(a - b) < 0.02


def _restate(record: dict, recorded: tuple, corrected: tuple, where: str) -> None:
    for key, old, new in zip(KEYS, recorded, corrected):
        if not (_near(record[key], old) or _near(record[key], new)):
            raise SystemExit(f"{where}: {key} is {record[key]}, expected {old} or {new}; nothing written")
        record[key] = new


def repair(book: dict, journal: list[dict], memory: dict) -> list[str]:
    report = []
    rows = {r["date"]: r for r in book["equity_history"]}
    entries = {e["session"]: e for e in journal}
    for day, (symbol, close, stale, agent, hold, recorded) in FIXES.items():
        corrected = tuple(round(value + qty * (close - used), 2)
                          for value, (qty, used) in zip(recorded, (agent, hold)))
        _restate(rows[day], recorded, corrected, f"book {day}")
        _restate(entries[day], recorded, corrected, f"journal {day}")
        rows[day]["repriced"] = True
        report.append(f"{day}  HANSEI {recorded[0]:,.2f} -> {corrected[0]:,.2f}   "
                      f"holding {recorded[1]:,.2f} -> {corrected[1]:,.2f}")
        for obs in memory["observations"]:
            if (obs["date"], obs["symbol"]) == (day, symbol) and _near(obs["close"], stale):
                if obs["judged"]:
                    report.append(f"{day}  {symbol}: already judged on the stale close; left as it is")
                else:
                    obs["close"] = close
                    report.append(f"{day}  {symbol}: remembered close {stale} -> {close}")
    return report


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    paths = [root / "paper_book_india.json", root / "forward_test" / "hansei_journal.json",
             root / "forward_test" / "hansei_memory.json"]
    data = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    report = repair(*data)
    for path, content in zip(paths, data):
        path.write_text(json.dumps(content, indent=2), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
