"""Thirteen ideas for a better HANSEI, tried on a hundred stock books by a rule fixed before the run.

    python -m scaata.research ideas plan      files the ideas and the pass rule (once; it cannot be rewritten)
    python -m scaata.research ideas run       runs them and writes research/ideas.json

Two kinds. *Inputs* add one advisor to the live three, with equal trust. *Rules* keep the live advisors and change
what is done with them. Every setting comes from the literature or from the live agent; none was searched.

Timing: a view for a session uses that session's NSE close and earlier. Crude, the rupee and US yields keep trading
after NSE shuts, so they are used one session late.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scaata.config import INDIA_TICKERS, ROOT_DIR
from scaata.research import baskets as B

PLAN_PATH = ROOT_DIR / "research" / "ideas_plan.json"
RESULTS_PATH = ROOT_DIR / "research" / "ideas.json"
SPANS = {"choose": ("2007-01-01", "2019-12-31"), "check": ("2020-01-01", None)}
LEVEL = 0.05
PEERS = 10
WORKERS = 3                # the laptop runs out of memory above this
IDEAS = {
    "macro_pull": ("input", "Where crude, the rupee and US yields pushed this stock over the last month, by its own past sensitivity."),
    "macro_catch_up": ("input", "The part of that push the stock has not moved by yet."),
    "peer_momentum": ("input", "Six-month momentum of the ten stocks that move most like it."),
    "peer_catch_up": ("input", "How far it lagged those ten over the last month."),
    "rank_momentum": ("input", "Its 12-month return (skipping the last month) ranked against every stock."),
    "near_high": ("input", "How close it is to its 52-week high, ranked against every stock."),
    "breadth": ("input", "Share of all stocks above their 200-day average."),
    "everything": ("input", "All seven inputs above added at once."),
    "index_brain": ("rule", "The live advisors read the whole market instead of each stock."),
    "own_and_index": ("rule", "Half the stock's own score, half the market's."),
    "tilt": ("rule", "Always invested: more in the book's strongest 12-month stocks, less in its weakest."),
    "rotate": ("rule", "Cash freed from weak stocks goes to the others, up to 1.5 slots each."),
    "vol_target": ("rule", "Hold less when the book swings more than its own norm; no other view."),
}


def plan() -> dict:
    """Files the ideas and the pass rule. Refuses to overwrite: the rule must be older than the results."""
    if PLAN_PATH.exists():
        raise FileExistsError(f"{PLAN_PATH.name} is already filed; the rule cannot be rewritten")
    filed = {"filed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "ideas": {k: {"kind": kind, "what": what} for k, (kind, what) in IDEAS.items()},
             "books": f"{B.SEEDS * B.PER_SEED} random five-stock books plus the owner's five",
             "spans": SPANS,
             "rule": [f"2007-2019: average Sharpe above the live rule's, one-sided p below {LEVEL} after Holm's "
                      f"correction for {len(IDEAS)} ideas",
                      "2020 on: average Sharpe above the live rule's with the 95% interval above zero",
                      "2020 on: average growth not below the live rule's",
                      "the owner's five: Sharpe not below the live rule's in either span"],
             "limits": ["Today's survivors only, so every return is flattered; the comparison between rules less so.",
                        "The years from 2020 have been looked at before for the live rule, though not for these ideas.",
                        "Orders fill at the next close; the news advisor is silent.",
                        "Books share one market, so the interval resamples days, not books."]}
    PLAN_PATH.write_text(json.dumps(filed, indent=2), encoding="utf-8")
    return filed


def _rank(frame: pd.DataFrame) -> pd.DataFrame:
    """Each day's cross-section as ranks from -1 to 1."""
    return (frame.rank(axis=1, pct=True) * 2 - 1).fillna(0.0)


def _steady(frame: pd.DataFrame) -> pd.DataFrame:
    """A signal in units of its own past year's size, squashed to -1..1."""
    return np.tanh(frame / frame.rolling(252, min_periods=126).std()).fillna(0.0)


def macro_expected(px: pd.DataFrame, factors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(expected, actual) one-month move of each stock beyond the market's. Expected = its sensitivities, measured
    on the year of weekly moves ending a month ago, times the last month's factor moves."""
    lag = factors.shift(1)
    move = np.log(lag[["crude", "rupee"]]).diff(5)
    move["us10y"] = lag["us10y"].diff(5)
    logs = np.log(px)
    own = logs.sub(logs.mean(axis=1), axis=0)
    week = own.diff(5)
    month = pd.DataFrame({"crude": np.log(lag["crude"]).diff(21), "rupee": np.log(lag["rupee"]).diff(21),
                          "us10y": lag["us10y"].diff(21)})
    x, y = move.values, week.values
    out = np.full(px.shape, np.nan)
    beta = None
    for t in range(252 + 26, len(px)):
        if beta is None or t % 21 == 0:
            rows = np.arange(t - 21 - 252, t - 21)
            ok = np.isfinite(x[rows]).all(1) & np.isfinite(y[rows]).all(1)
            if ok.sum() < 200:
                continue
            a, b = x[rows][ok], y[rows][ok]
            a, b = a - a.mean(0), b - b.mean(0)
            scale = a.std(0)
            z = a / scale
            # ridge: a year of overlapping weeks is about fifty real observations, so shrink the sensitivities
            beta = np.linalg.solve(z.T @ z + 0.2 * len(z) * np.eye(3), z.T @ b) / scale[:, None]
        out[t] = month.values[t] @ beta
    return pd.DataFrame(out, px.index, px.columns), own.diff(21)


def peer_means(px: pd.DataFrame, frames: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Each frame averaged over a stock's ten closest movers, chosen on the past year and refreshed every quarter."""
    returns = np.log(px).diff().fillna(0.0).values
    returns = returns - np.nanmean(returns, axis=1, keepdims=True)
    out = [np.full(px.shape, np.nan) for _ in frames]
    values = [f.values for f in frames]
    for t0 in range(253, len(px), 63):
        corr = np.corrcoef(returns[t0 - 252:t0].T)
        np.fill_diagonal(corr, -np.inf)
        near = np.argsort(corr, axis=1)[:, -PEERS:]
        stop = min(t0 + 63, len(px))
        for o, v in zip(out, values):
            o[t0:stop] = v[t0:stop][:, near].mean(axis=2)
    return [pd.DataFrame(o, px.index, px.columns) for o in out]


def inputs(px: pd.DataFrame, factors: pd.DataFrame) -> dict[str, pd.DataFrame]:
    expected, actual = macro_expected(px, factors)
    six, month = px.shift(21) / px.shift(126) - 1, px / px.shift(21) - 1
    peers_six, peers_month = peer_means(px, [six, month])
    above = (px > px.rolling(200).mean()).astype(float).where(px.rolling(200).mean().notna()).mean(axis=1)
    return {
        "macro_pull": _steady(expected),
        "macro_catch_up": _steady(expected - actual),
        "peer_momentum": np.tanh(peers_six / 0.15).fillna(0.0),
        "peer_catch_up": _steady(peers_month - month),
        "rank_momentum": _rank(px.shift(21) / px.shift(252) - 1),
        "near_high": _rank(px / px.rolling(252).max()),
        "breadth": pd.DataFrame(np.repeat((above.fillna(0.5).values * 2 - 1)[:, None], px.shape[1], axis=1),
                                px.index, px.columns),
    }


def _targets(name: str, px: pd.DataFrame, books: np.ndarray, live: pd.DataFrame) -> np.ndarray:
    """The three rules whose sizes depend on what else is in the book."""
    if name == "tilt":
        strength = (px.shift(21) / px.shift(252) - 1).fillna(0.0).values[:, books]
        return 0.5 + 0.25 * strength.argsort(axis=2).argsort(axis=2)       # 0.5, 0.75, 1, 1.25, 1.5: always full
    if name == "rotate":
        want = np.clip(1 + 2 * live.values, 0, 1)[:, books]
        total = want.sum(axis=2, keepdims=True)
        return np.minimum(1.5, want * B.SIZE / np.maximum(total, 1e-9))
    swing = pd.DataFrame(px.pct_change().values[:, books].mean(axis=2), px.index).rolling(20).std()
    size = (swing.rolling(756, min_periods=126).median() / swing).clip(upper=1).fillna(1.0).values
    return np.repeat(size[:, :, None], B.SIZE, axis=2)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    from scaata.macroverse import factors as F

    px = B.panel()
    macro = F.aligned(px.index)[["crude", "rupee"]]
    rates, _ = F.load_rates()
    macro["us10y"] = rates["us10y"].reindex(rates.index.union(px.index)).ffill().reindex(px.index)
    return px, macro


def curve(name: str, px: pd.DataFrame, macro: pd.DataFrame, books: np.ndarray) -> dict:
    """The replay of one idea (or of "live") on every book."""
    own = B.views(px)
    live = B.equal_trust_score(own)
    if name == "live":
        return B.simulate(px, books, live)
    if name in ("tilt", "rotate", "vol_target"):
        return B.simulate(px, books, live, target=_targets(name, px, books, live))
    if name in ("index_brain", "own_and_index"):
        index = px.pct_change().mean(axis=1).add(1).fillna(1.0).cumprod().to_frame("index")
        whole = B.equal_trust_score(B.views(index))["index"].values[:, None]
        score = live * 0 + whole if name == "index_brain" else 0.5 * live + 0.5 * whole
        return B.simulate(px, books, score)
    extra = inputs(px, macro)
    chosen = extra if name == "everything" else {name: extra[name]}
    return B.simulate(px, books, B.equal_trust_score({**own, **chosen}, seats=4 + len(chosen)))


def _measure(name: str) -> tuple[str, dict]:
    px, macro = load()
    cols = list(px.columns)
    books = np.vstack([[cols.index(s) for s in INDIA_TICKERS], B.draw(cols)])
    run, live = curve(name, px, macro, books), curve("live", px, macro, books)
    days, out = run["days"], {}
    for span, (start, end) in SPANS.items():
        keep = (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end or days[-1]))
        a, b, h = (z[keep] for z in (run["curve"], live["curve"], run["hold"]))
        mean = lambda f, z: float(f(z)[1:].mean())   # noqa: E731
        sharpe = lambda z: B.sharpe(z[1:] / z[:-1] - 1)   # noqa: E731
        out[span] = {"vs_live": B.compare(a[:, 1:], b[:, 1:], days[keep]),
                     "vs_holding": B.compare(a[:, 1:], h[:, 1:], days[keep]),
                     "sharpe": mean(sharpe, a), "growth": mean(lambda z: B.cagr(z, days[keep]), a),
                     "worst_fall": mean(B.worst_fall, a), "invested": float(run["invested"][keep][:, 1:].mean()),
                     "owner": {"sharpe": float(sharpe(a)[0]), "sharpe_vs_live": float(sharpe(a)[0] - sharpe(b)[0]),
                               "growth": float(B.cagr(a, days[keep])[0]), "worst_fall": float(B.worst_fall(a)[0]),
                               "growth_vs_holding": float(B.cagr(a, days[keep])[0] - B.cagr(h, days[keep])[0])}}
    out["trades_a_year"] = float(run["trades"][1:].mean() / ((days[-1] - days[0]).days / 365.25))
    return name, out


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values: the chance of one false win anywhere in the family."""
    out, floor = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        floor = max(floor, min(1.0, p[k] * (len(p) - i)))
        out[k] = floor
    return out


def judge(measured: dict) -> dict:
    adjusted = holm({k: measured[k]["choose"]["vs_live"]["p"] for k in IDEAS})
    out = {}
    for k in IDEAS:
        early, late = measured[k]["choose"], measured[k]["check"]
        checks = {"chosen": adjusted[k] < LEVEL and early["vs_live"]["sharpe"] > 0,
                  "confirmed": late["vs_live"]["sharpe_low"] > 0,
                  "growth_kept": late["vs_live"]["growth"] >= 0,
                  "owner_not_worse": min(early["owner"]["sharpe_vs_live"], late["owner"]["sharpe_vs_live"]) >= 0}
        out[k] = {"p_adjusted": adjusted[k], "checks": checks, "passed": all(checks.values())}
    return out


def run() -> dict:
    if not PLAN_PATH.exists():
        raise FileNotFoundError("File the plan first: python -m scaata.research ideas plan")
    filed = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if set(filed["ideas"]) != set(IDEAS):
        raise ValueError("the ideas in the code are not the ones that were filed")
    with ProcessPoolExecutor(WORKERS) as pool:
        measured = dict(pool.map(_measure, ["live", *IDEAS]))
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "plan_filed_utc": filed["filed_utc"], "live": measured["live"],
              "ideas": {k: {**measured[k], **v} for k, v in judge(measured).items()}}
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def show(report: dict) -> None:
    print(f"{'':<16}{'2007-19 vs live':>24}{'2020- vs live':>30}{'growth':>9}{'fall':>8}{'owner 07/20':>15}  pass")
    for k, r in {"live": {**report["live"], "passed": None, "p_adjusted": float('nan')}, **report["ideas"]}.items():
        a, b = r["choose"], r["check"]
        print(f"{k:<16}{a['vs_live']['sharpe']:>+8.3f} p{a['vs_live']['p']:.3f}/{r['p_adjusted']:.2f}"
              f"{b['vs_live']['sharpe']:>+12.3f} ({b['vs_live']['sharpe_low']:+.3f}..{b['vs_live']['sharpe_high']:+.3f})"
              f"{b['vs_live']['growth']:>+8.2%}{b['worst_fall']:>8.1%}"
              f"{a['owner']['sharpe_vs_live']:>+8.2f}{b['owner']['sharpe_vs_live']:>+7.2f}  {r['passed']}")
