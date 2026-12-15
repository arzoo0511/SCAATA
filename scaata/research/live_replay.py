"""Does the live record survive having the future deleted?

    python -m scaata.research live-replay      ->  research/live_replay.json

The Lab's look-ahead test checks the backtest. This checks the thing that actually matters for the proof: the
decisions the live agent wrote down. For every session in the journal and every stock, the advisors' views are
recomputed from prices cut off at that session (nothing later exists), and compared with the views the agent
recorded at the time. If they match, the live record used only what was known then, and the live agent and the
backtest agree about what the advisors say. A view that differs is either a leak, a change to the code since, or a
price that was revised afterwards (adjusted prices move when a dividend is paid), and the report says how big.

Two more things are replayed from the journal alone:

    the score      each decision's score must equal the trust-weighted sum of its own recorded views
    the target     the exposure the brain asked for must follow from that score

A stock-day that does not match is checked once more against the views of the session before. If those match
exactly, the agent had not yet received that day's price when it decided: stale by a day, not a look ahead.

The news advisor cannot be recomputed (headlines are not in the price file), so it is left out of the comparison.
Whether an order was sent on a given day also depends on the book's state and the waiting rule, which the journal
does not hold; orders are not replayed.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scaata.agent import advisors, brain
from scaata.agent.memory import SILENT
from scaata.config import ROOT_DIR
from scaata.research.phase_a import _clean

LIVE_REPLAY_PATH = ROOT_DIR / "research" / "live_replay.json"
TOLERANCE = 0.02            # views are rounded to 3 places; a revised adjusted price moves a view by a little
EXACT = 0.0015              # a view this close is the same view (it is stored to 3 places)
SCORE_TOLERANCE = 0.0015    # the stored score is itself rounded to 3 places
TARGET_TOLERANCE = 0.0025
PRICE_TOLERANCE = 0.005     # a recorded close within half a percent of the snapshot's is the same price


def replay(journal: list[dict], closes: pd.DataFrame, memory: dict | None = None, tolerance: float = TOLERANCE) -> dict:
    technical = [a for a in advisors.ADVISORS if a != "news"]
    compared = exact = within = 0
    gaps: list[float] = []
    mismatches, flips, skipped = [], [], []
    score_checked = score_ok = target_ok = 0
    score_failures = []
    cells = []
    sessions = 0
    for entry in journal:
        day = pd.Timestamp(entry["session"])
        if day not in closes.index:
            skipped.append(entry["session"])
            continue
        sessions += 1
        for d in entry["decisions"]:
            history = closes[d["symbol"]].loc[:day].dropna()          # nothing after `day` is visible
            again = advisors.views(history, None)
            worst = 0.0
            for a in technical:
                if a not in d["views"]:
                    continue
                live, redo = float(d["views"][a]), float(again[a])
                gap = abs(live - redo)
                compared += 1
                gaps.append(gap)
                worst = max(worst, gap)
                exact += gap <= EXACT
                within += gap <= tolerance
                row = {"session": entry["session"], "symbol": d["symbol"], "advisor": a, "live": live,
                       "replayed": redo, "gap": round(gap, 4)}
                if gap > tolerance:
                    mismatches.append(row)
                spoke_live, spoke_redo = abs(live) >= SILENT, abs(redo) >= SILENT
                if spoke_live != spoke_redo or (spoke_live and np.sign(live) != np.sign(redo)):
                    flips.append(row)
            cells.append({"session": entry["session"], "symbol": d["symbol"], "gap": round(worst, 4),
                          "written": str(entry.get("ran_utc", ""))[:10],
                          "status": _status(worst, d["views"], history, day, technical)})
            if "score" in d and entry.get("weights"):
                score = brain.combined_score(d["views"], entry["weights"])
                score_checked += 1
                good = abs(score - d["score"]) <= SCORE_TOLERANCE
                score_ok += good
                target_ok += abs(brain.target_from_score(d["score"]) - d["target_exposure"]) <= TARGET_TOLERANCE
                if not good:
                    score_failures.append({"session": entry["session"], "symbol": d["symbol"],
                                           "recorded": d["score"], "recomputed": round(score, 3)})
    out = {"sessions_checked": sessions, "sessions_not_in_prices": skipped, "views_compared": compared,
           "exact": int(exact), "within_tolerance": int(within), "tolerance": tolerance,
           "largest_gap": float(max(gaps)) if gaps else None, "mean_gap": float(np.mean(gaps)) if gaps else None,
           "mismatches": mismatches[:25], "mismatch_count": len(mismatches),
           "opinion_flips": flips[:25], "opinion_flip_count": len(flips),
           "scores": {"checked": score_checked, "reproduced": int(score_ok), "targets_follow": int(target_ok),
                      "failures": score_failures[:25]},
           "stale_stock_days": sum(c["status"] == "one_day_old" for c in cells),
           "unexplained_stock_days": sum(c["status"] == "differs" for c in cells),
           "cells": cells}
    if memory is not None:
        out["prices"] = _price_check(memory, closes)
    out["verdict"] = verdict(out)
    return out


def _status(worst: float, recorded: dict, history: pd.Series, day: pd.Timestamp, technical: list[str]) -> str:
    """How one stock-day fared: "exact", "one_day_old" (the views of the session before) or "differs"."""
    if worst <= EXACT:
        return "exact"
    if len(history) > 1 and history.index[-1] == day:
        before = advisors.views(history.iloc[:-1], None)
        if all(abs(float(recorded[a]) - before[a]) <= EXACT for a in technical if a in recorded):
            return "one_day_old"
    return "differs"


def _price_check(memory: dict, closes: pd.DataFrame) -> dict:
    """How far the closes the agent saw then are from the closes on file now."""
    diffs = []
    for o in memory.get("observations", []):
        day = pd.Timestamp(o["date"])
        if o["symbol"] in closes.columns and day in closes.index and np.isfinite(closes.at[day, o["symbol"]]):
            diffs.append(abs(o["close"] / float(closes.at[day, o["symbol"]]) - 1))
    return {"compared": len(diffs), "largest_relative_gap": float(max(diffs)) if diffs else None,
            "beyond_tolerance": int(sum(g > PRICE_TOLERANCE for g in diffs))}


def verdict(result: dict) -> str:
    n = result["views_compared"]
    if not n:
        return "Nothing to compare: no journal session falls inside the price file."
    bad, flips = result["mismatch_count"], result["opinion_flip_count"]
    scores = result["scores"]
    bits = [f"{result['exact']} of {n} recorded views are reproduced exactly from prices cut off at their own session "
            f"(largest gap {result['largest_gap']:.3f})"]
    if bad:
        bits.append(f"{bad} differ by more than {result['tolerance']:.2f}, of which {flips} change what the advisor "
                    f"said (silent versus speaking, or the sign)")
    stale = result.get("stale_stock_days", 0)
    if stale:
        bits.append(f"{stale} stock-day(s) that differ are exactly the previous session's views: that day's price had "
                    f"not arrived")
    if scores["checked"] and scores["reproduced"] < scores["checked"]:
        bits.append(f"{scores['checked'] - scores['reproduced']} of {scores['checked']} scores do not follow from "
                    f"their own recorded views and trust")
    prices = result.get("prices")
    if prices and prices["beyond_tolerance"]:
        bits.append(f"{prices['beyond_tolerance']} recorded closes differ from the price file by more than "
                    f"{PRICE_TOLERANCE:.1%} (largest {prices['largest_relative_gap']:.1%}): prices were revised since")
    return "; ".join(bits) + "."


def run(path: Path | None = None) -> dict:
    from scaata.agent.daily import load_journal
    from scaata.agent.memory import load_memory
    from scaata.research import prices

    _, closes, meta = prices.load()
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "prices_sha256": meta.get("sha256"), "prices_through": meta.get("last"),
           **replay(load_journal(), closes, load_memory())}
    out = _clean(out)
    path = path or LIVE_REPLAY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out
