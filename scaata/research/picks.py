"""If HANSEI could choose what to own, would it do better? Three rules, judged by criteria filed before the run.

    python -m scaata.research picks plan
    python -m scaata.research picks run       writes research/picks.json

Each rule runs on a hundred random halves of the stock list, so no single lucky stock can carry it, and is compared
with owning every stock in the same half equally. Both sides hold today's survivors, so that bias mostly cancels;
it does not cancel fully, because a rule that buys winners never meets the winners that later went bust.

    strongest           the fifth of stocks with the best 12-month return (skipping the last month), always invested
    strongest_guarded   the same stocks, each sized by HANSEI's live rule and checked every day
    all_guarded         every stock, each sized by HANSEI's live rule: what more stocks do without any choosing

Decided at a close, traded at the next close, NSE costs on every rupee, idle cash in a liquid fund, never borrows.
Stocks are re-chosen at the first close of a month. Nothing here was tuned: the fifth and the monthly step are the
wide paper book's, and the guard is the live brain's own thresholds.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scaata.agent import brain
from scaata.config import INDIA_TICKERS, ROOT_DIR
from scaata.live.paper_book import COST_PER_SIDE, liquid_yield
from scaata.research import baskets as B
from scaata.research.ideas import LEVEL, SPANS, WORKERS, holm

PLAN_PATH = ROOT_DIR / "research" / "picks_plan.json"
RESULTS_PATH = ROOT_DIR / "research" / "picks.json"
HALVES, FRACTION = 100, 0.2
RULES = {"strongest": "The fifth of stocks with the best 12-month return, always invested.",
         "strongest_guarded": "The same stocks, each sized by HANSEI's live rule.",
         "all_guarded": "Every stock, each sized by HANSEI's live rule."}


def plan() -> dict:
    if PLAN_PATH.exists():
        raise FileExistsError(f"{PLAN_PATH.name} is already filed; the rule cannot be rewritten")
    filed = {"filed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rules": RULES,
             "against": "owning every stock in the same half equally, rebalanced monthly, same costs",
             "halves": HALVES, "fraction": FRACTION, "spans": SPANS,
             "rule": [f"2007-2019: Sharpe above owning everything, one-sided p below {LEVEL} after Holm's correction",
                      "2020 on: Sharpe above owning everything with the 95% interval above zero",
                      "2020 on: average growth not below owning everything"],
             "if_it_passes": "It joins the wide paper book as one more fake-money sleeve, forward only. It does not "
                             "touch the owner's five stocks.",
             "limits": ["Today's survivors only.", "The wide study has already seen momentum work on these stocks, so "
                        "'strongest' is a repeat; the guard and its combination are new.",
                        "Closes only: orders fill at the next close."]}
    PLAN_PATH.write_text(json.dumps(filed, indent=2), encoding="utf-8")
    return filed


def halves(n: int, count: int = HALVES) -> np.ndarray:
    """count x n membership table; each row holds half the stocks."""
    out = np.zeros((count, n), bool)
    for i in range(count):
        out[i, np.random.default_rng(1000 + i).choice(n, n // 2, replace=False)] = True
    return out


def chosen(strength: np.ndarray, member: np.ndarray, fraction: float = FRACTION) -> np.ndarray:
    """The strongest `fraction` of each half's stocks on one day."""
    ranked = np.where(member & np.isfinite(strength), strength, -np.inf)
    k = max(1, int(round(member[0].sum() * fraction)))
    out = np.zeros_like(member)
    np.put_along_axis(out, np.argsort(-ranked, axis=1, kind="stable")[:, :k], True, axis=1)
    return out & np.isfinite(ranked)


def simulate(px: pd.DataFrame, member: np.ndarray, pick: bool, guard: bool, start: str = B.START) -> dict:
    """One rule on every half at once."""
    keep = px.index >= pd.Timestamp(start)
    first = int(np.argmax(keep))
    days, c = px.index[keep], px.values[keep]
    strength = (px.shift(21) / px.shift(252) - 1).values[keep]
    size = np.clip(1 + 2 * B.equal_trust_score(B.views(px)).values[keep], 0, 1) if guard else np.ones_like(c)
    new_month = np.r_[True, px.index[1:].month != px.index[:-1].month][first:]
    b, n = member.shape
    value, cash = np.zeros((b, n)), np.ones(b)
    goal, last = np.full((b, n), np.nan), np.full((b, n), B.NEVER)
    owned, slot_count = member, member.sum(1)
    curve, invested, traded = np.empty((len(days), b)), np.empty((len(days), b)), np.zeros(b)
    for i, day in enumerate(days):
        if i:
            value = value * (c[i] / c[i - 1])
            cash = cash * (1 + liquid_yield(day.year)) ** ((day - days[i - 1]).days / 365)
            due = np.isfinite(goal)
            equity = cash + value.sum(1)
            delta = np.where(due, np.nan_to_num(goal) * equity[:, None], value) - value
            sold, bought = -np.minimum(delta, 0).sum(1), np.maximum(delta, 0).sum(1)
            money = np.maximum(cash + sold * (1 - COST_PER_SIDE), 0) / (1 + COST_PER_SIDE)
            scale = np.where(bought > 0, np.minimum(1, money / np.maximum(bought, 1e-12)), 1)
            delta = np.where(delta > 0, delta * scale[:, None], delta)
            cash = cash - delta.sum(1) - np.abs(delta).sum(1) * COST_PER_SIDE
            value = value + delta
            traded += np.abs(delta).sum(1) / equity
            last[np.abs(delta) > 1e-9] = i
        equity = cash + value.sum(1)
        curve[i], invested[i] = equity, value.sum(1) / equity
        if new_month[i] or i == 0:
            owned = chosen(strength[i][None], member) if pick else member
            slot_count = np.maximum(owned.sum(1), 1)
            goal = np.where(owned, size[i][None], 0.0) / slot_count[:, None]
            goal = np.where((goal == 0) & (value == 0), np.nan, goal)
        elif guard:
            want = np.where(owned, size[i][None], 0.0)
            have = value / equity[:, None] * slot_count[:, None]
            act = owned & (np.abs(want - have) >= brain.ACT_THRESHOLD) & (i - last >= brain.MIN_HOLD_DAYS)
            goal = np.where(act, want / slot_count[:, None], np.nan)
        else:
            goal = np.full((b, n), np.nan)
    years = (days[-1] - days[0]).days / 365.25
    return {"days": days, "curve": curve, "invested": invested, "turnover_a_year": float(traded.mean() / years)}


def _run(name: str) -> tuple[str, dict]:
    px = B.panel()
    member = halves(px.shape[1])
    return name, simulate(px, member, name.startswith("strongest"), name.endswith("guarded"))


def _span(run: dict, base: dict, five: dict, start: str, end: str | None) -> dict:
    days = run["days"]
    keep = (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end or days[-1]))
    a, b, d = run["curve"][keep], base["curve"][keep], days[keep]
    out = {"vs_everything": B.compare(a, b, d), "sharpe": float(B.sharpe(a[1:] / a[:-1] - 1).mean()),
           "growth": float(B.cagr(a, d).mean()), "worst_fall": float(B.worst_fall(a).mean()),
           "invested": float(run["invested"][keep].mean())}
    for k in ("hold", "curve"):
        z = five[k][keep]
        out["owner_holding" if k == "hold" else "owner_hansei"] = {
            "sharpe": float(B.sharpe(z[1:] / z[:-1] - 1)[0]), "growth": float(B.cagr(z, d)[0]),
            "worst_fall": float(B.worst_fall(z)[0])}
    return out


def judge(measured: dict) -> dict:
    adjusted = holm({k: measured[k]["choose"]["vs_everything"]["p"] for k in RULES})
    out = {}
    for k in RULES:
        early, late = measured[k]["choose"]["vs_everything"], measured[k]["check"]["vs_everything"]
        checks = {"chosen": adjusted[k] < LEVEL and early["sharpe"] > 0, "confirmed": late["sharpe_low"] > 0,
                  "growth_kept": late["growth"] >= 0}
        out[k] = {"p_adjusted": adjusted[k], "checks": checks, "passed": all(checks.values())}
    return out


def run() -> dict:
    if not PLAN_PATH.exists():
        raise FileNotFoundError("File the plan first: python -m scaata.research picks plan")
    filed = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if filed["rules"] != RULES or filed["fraction"] != FRACTION or filed["halves"] != HALVES:
        raise ValueError("the rules in the code are not the ones that were filed")
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = dict(pool.map(_run, ["everything", *RULES]))
    px = B.panel()
    cols = list(px.columns)
    five = B.simulate(px, np.array([[cols.index(s) for s in INDIA_TICKERS]]), B.equal_trust_score(B.views(px)))
    measured = {k: {**{s: _span(runs[k], runs["everything"], five, *SPANS[s]) for s in SPANS},
                    "turnover_a_year": runs[k]["turnover_a_year"]} for k in runs}
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "plan_filed_utc": filed["filed_utc"], "stocks": px.shape[1], "everything": measured["everything"],
              "rules": {k: {**measured[k], **v} for k, v in judge(measured).items()}}
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def show(report: dict) -> None:
    for span in SPANS:
        print(f"{span}: {SPANS[span][0]} to {SPANS[span][1] or 'now'}")
        e = report["everything"][span]
        for k in ("owner_holding", "owner_hansei"):
            print(f"  {k:<18} Sharpe {e[k]['sharpe']:.2f}  growth {e[k]['growth']:+.1%}  worst fall {e[k]['worst_fall']:.1%}")
        for k, r in {"everything": report["everything"], **report["rules"]}.items():
            s, v = r[span], r[span]["vs_everything"]
            print(f"  {k:<18} Sharpe {s['sharpe']:.2f}  growth {s['growth']:+.1%}  worst fall {s['worst_fall']:.1%}  "
                  f"invested {s['invested']:.0%}  turnover {r['turnover_a_year']:.1f}x | vs everything {v['sharpe']:+.3f} "
                  f"({v['sharpe_low']:+.3f}..{v['sharpe_high']:+.3f}) p {v['p']:.3f} growth {v['growth']:+.2%} "
                  f"({v['growth_low']:+.2%}..{v['growth_high']:+.2%})")
    for k, r in report["rules"].items():
        print(f"{k}: {'PASSED' if r['passed'] else 'not passed'}  {r['checks']}  adjusted p {r['p_adjusted']:.3f}")
