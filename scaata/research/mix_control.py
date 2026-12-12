"""Is HANSEI's smaller fall more than being less invested?

    python -m scaata.research mix-control      ->  research/mix_control.json

HANSEI's headline edge is a shallower worst fall than holding. But a book that keeps part of its money in cash
has a shallower fall whatever it does with the rest. Before crediting the *advisors* with the smaller fall, this
asks what a dull rule would have got by simply sitting at the same average exposure:

    holding              the five stocks, bought once, never sold
    constant mix         holding and the liquid fund, rebalanced daily to HANSEI's AVERAGE share in stocks
    volatility-matched   the same mix, sized so its day-to-day swings equal HANSEI's (no leverage)
    same-exposure path   holding and the liquid fund, at the share HANSEI actually had in stocks on each day
                         (which hands the mix HANSEI's timing, so only stock selection is left to judge)

Then the edge over holding is split in two: the part a constant mix gets for free (exposure) and the part left
over for HANSEI itself (timing and selection). The leftover is the only part the advisors can claim.

Fairness: the mixes pay no trading costs and rebalance for nothing, which flatters them, so a leftover edge is
if anything understated. HANSEI's exposure for a day is its share in stocks at the PREVIOUS close, the same
convention as the live report card. The mixes are yardsticks, not strategies: the average exposure is known only
afterwards.

Uses the real backtest (`bt.simulate`) on the frozen price snapshot, so nothing here touches the live agent.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scaata.agent import backtest as bt
from scaata.config import ROOT_DIR
from scaata.evaluation.stats import paired_block_bootstrap_prob_better
from scaata.live.paper_book import liquid_yield
from scaata.research.phase_a import _clean

MIX_CONTROL_PATH = ROOT_DIR / "research" / "mix_control.json"
SPANS = {"tune": ("2007-01-01", "2019-12-31"), "holdout": ("2020-01-01", None), "all": ("2007-01-01", None)}
LINES = ("hansei", "holding", "constant_mix", "volatility_matched_mix", "same_exposure_path")
LABELS = {"hansei": "HANSEI (the live rule)", "holding": "Holding the five stocks",
          "constant_mix": "Holding + liquid fund at HANSEI's average exposure",
          "volatility_matched_mix": "Holding + liquid fund with HANSEI's day-to-day swings",
          "same_exposure_path": "Holding + liquid fund at HANSEI's exposure on each day"}


def cash_returns(days) -> np.ndarray:
    """What idle cash earned between consecutive sessions, as the backtest credits it (first entry is 0)."""
    out = [0.0]
    for prev, today in zip(days[:-1], days[1:]):
        out.append((1 + liquid_yield(today.year)) ** ((today - prev).days / 365) - 1)
    return np.array(out)


def mix_curve(market: np.ndarray, cash: np.ndarray, exposure, start: float = bt.START_CASH) -> np.ndarray:
    """Equity curve of a book that holds `exposure` (a number, or one per day) in the stocks and the rest in
    cash, rebalanced every day. `market` and `cash` are daily returns, aligned, first entry for day 1."""
    e = np.broadcast_to(np.asarray(exposure, dtype=float), market.shape)
    growth = 1 + e * market + (1 - e) * cash
    return np.concatenate([[start], start * np.cumprod(growth)])


def control(run: dict) -> dict:
    """The yardsticks and the split of HANSEI's edge, for one `bt.simulate` run."""
    days, curve, hold, invested = run["days"], run["curve"], run["bh_curve"], np.asarray(run["invested"])
    market = hold[1:] / hold[:-1] - 1
    cash = cash_returns(days)[1:]
    own = curve[1:] / curve[:-1] - 1
    average = float(invested.mean())
    swing_ratio = float(own.std(ddof=1) / market.std(ddof=1)) if market.std(ddof=1) > 0 else 0.0
    matched = float(np.clip(swing_ratio, 0.0, 1.0))
    curves = {"hansei": curve, "holding": hold,
              "constant_mix": mix_curve(market, cash, average),
              "volatility_matched_mix": mix_curve(market, cash, matched),
              "same_exposure_path": mix_curve(market, cash, invested[:-1])}
    stats = {name: bt._stats(c, days) for name, c in curves.items()}
    beats = {name: float(paired_block_bootstrap_prob_better(curve, curves[name]))
             for name in ("holding", "constant_mix", "volatility_matched_mix", "same_exposure_path")}
    split = {}
    for metric in ("max_drawdown", "sharpe", "cagr"):
        total = stats["hansei"][metric] - stats["holding"][metric]
        free = stats["constant_mix"][metric] - stats["holding"][metric]
        split[metric] = {"edge_over_holding": total, "from_exposure_alone": free, "left_for_hansei": total - free}
    return {"start": str(days[0].date()), "end": str(days[-1].date()), "sessions": len(days),
            "average_exposure": average, "matched_exposure": matched, "lines": stats, "split": split,
            "prob_hansei_sharpe_better": beats,
            "cost_free_mix": "The mixes pay no trading costs, which flatters them; a leftover edge is understated."}


def verdict(result: dict) -> str:
    """One plain sentence, from the numbers only. Drawdowns are negative, so a positive edge is a shallower fall."""
    d = result["split"]["max_drawdown"]
    total, free, left = d["edge_over_holding"], d["from_exposure_alone"], d["left_for_hansei"]
    if total <= 0.005:
        return "HANSEI's worst fall was not shallower than holding's, so there is no fall edge to explain."
    base = (f"HANSEI's worst fall is {total * 100:.1f} points shallower than holding's; a constant mix at the same "
            f"average exposure ({result['average_exposure']:.0%}) gets {free * 100:.1f} of those points")
    if left >= 0.01:
        return base + f", leaving {left * 100:.1f} points ({left / total:.0%}) for the advisors."
    if left <= -0.01:
        return base + f"; HANSEI's fall is {-left * 100:.1f} points DEEPER than that mix's. The advisors added nothing here."
    return base + ", so the advisors' share is within one point: the smaller fall is exposure."


def run(path: Path | None = None) -> dict:
    from scaata.research.engine import Engine

    started = time.time()
    engine = Engine(periods=SPANS)
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "prices_sha256": engine.meta.get("sha256"), "prices_through": engine.meta.get("last"),
           "labels": LABELS, "spans": {}}
    for span in SPANS:
        result = control(engine.baseline(span))
        result["verdict"] = verdict(result)
        out["spans"][span] = result
    out["runtime_seconds"] = round(time.time() - started, 1)
    out = _clean(out)
    path = path or MIX_CONTROL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out
