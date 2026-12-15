"""Could learning show up at all? The ceiling, and where the live learner sits under it.

    python -m scaata.research headroom      ->  research/headroom.json

Phase A asked whether any learner beats equal trust and found none. This asks the question before it: how much is
there to win? If even the best FIXED mix of the advisors, picked with full hindsight, barely beats equal trust, then
no learner could show a difference in returns, and the proof of learning has to come from somewhere else (for
example a planted bad advisor being demoted, which the poison test already does).

Everything is scored the way the brain acts on a view: follow its sign, and see what the stock did over the next 20
sessions against cash ("payoff"). The Brier score of the forecast is shown beside it. The news advisor is left out:
it is silent in this history, so a weight on it only shrinks the other views and says nothing about skill.

What is reported, for the tuning years, the later years and everything:

    equal trust            the yardstick
    live learner           the real one, replayed, with the news advisor left out
    each advisor alone     and their average, which is what picking one of them at random would earn
    random mixes           2,000 random fixed mixes; where equal trust and the live learner rank among them
    best mix in hindsight  the ceiling, over every fixed mix including one advisor alone (the learner itself keeps
                           at least 5% on each, so it cannot quite reach the corners). It is flattered by having been chosen on the same days it is scored on,
                           so it is also compared with luck: the same search on outcomes slid by a year or more
                           (views and outcomes no longer line up), which is what "no skill at all" looks like
    best mix chosen on the tuning years, scored on the later years: what a one-off choice could really have won

Nothing here touches the live agent.
"""
from __future__ import annotations

import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scaata.agent import backtest as bt
from scaata.agent.memory import MIN_WEIGHT, SILENT
from scaata.config import ROOT_DIR
from scaata.research import learners as L, prices
from scaata.research.phase_a import _clean

HEADROOM_PATH = ROOT_DIR / "research" / "headroom.json"
GRID_STEP = 0.025          # mixes are searched on a grid this fine
RANDOM_MIXES = 2000
SHIFTS = 200               # slid-outcome trials that show what the search finds when there is no skill
MIN_SHIFT = 260            # sessions: outcomes are slid at least a year so views and outcomes no longer line up
SPAN_NAMES = ("all", "tune", "holdout")


def grid_mixes(n: int, step: float = GRID_STEP, floor: float = MIN_WEIGHT) -> np.ndarray:
    """Every way of splitting trust among `n` advisors in steps of `step`, none below `floor`."""
    units = int(round((1 - n * floor) / step))
    rows = []
    for bars in itertools.combinations(range(units + n - 1), n - 1):
        edges = (-1, *bars, units + n - 1)
        counts = [edges[i + 1] - edges[i] - 1 for i in range(n)]
        rows.append(floor + step * np.array(counts))
    return np.array(rows)


def random_mixes(n: int, draws: int, seed: int = 0, floor: float = MIN_WEIGHT) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return floor + (1 - n * floor) * rng.dirichlet(np.ones(n), size=draws)


CHUNK = 200                # mixes scored at a time, to keep the working arrays small


def _combined(arrays: dict, mixes: np.ndarray, cols: list[int]) -> np.ndarray:
    """(mixes, days, stocks): the combined view of each mix."""
    return np.einsum("tsa,ma->mts", arrays["views"][:, :, cols], mixes)


def _sign_of(combined: np.ndarray) -> np.ndarray:
    """+1 / -1 where the combined view speaks, 0 where it is silent."""
    return np.where(np.abs(combined) >= SILENT, np.sign(combined), 0.0)


def signs_of(arrays: dict, mixes: np.ndarray, cols: list[int]) -> np.ndarray:
    return np.concatenate([_sign_of(_combined(arrays, mixes[i:i + CHUNK], cols)).astype(np.float32)
                           for i in range(0, len(mixes), CHUNK)])


def payoff_by_day(signs: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    """(mixes, days): average over stocks of sign x forward return; NaN on days with any outcome still unknown."""
    known = np.isfinite(fwd)
    pay = np.einsum("mts,ts->mt", signs, np.where(known, fwd, 0.0).astype(np.float32)) / fwd.shape[1]
    pay[:, ~known.all(axis=1)] = np.nan
    return pay


def mix_scores(arrays: dict, mixes: np.ndarray, cols: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(payoff by day, Brier score by day), each (mixes, days). Brier: lower is better."""
    f = arrays["fwd"]
    y = (f > 0).astype(float)
    valid = np.isfinite(f) & (f != 0)
    count = valid.sum(axis=1)
    pays, briers = [], []
    for i in range(0, len(mixes), CHUNK):
        combined = _combined(arrays, mixes[i:i + CHUNK], cols)
        pays.append(payoff_by_day(_sign_of(combined).astype(np.float32), f))
        sq = np.where(valid[None], (0.5 + L.P_SCALE * np.clip(combined, -1, 1) - y[None]) ** 2, 0.0)
        with np.errstate(all="ignore"):
            b = sq.sum(axis=2) / count[None]
        b[:, count == 0] = np.nan
        briers.append(b)
    return np.concatenate(pays), np.concatenate(briers)


def span_masks(days) -> dict[str, np.ndarray]:
    return {"all": np.ones(len(days), bool), **{k: L.span_mask(days, k) for k in L.SPANS}}


def _gap_row(diff: np.ndarray) -> dict:
    mean, low, high, p = L._block_bootstrap(diff)
    return {"mean": mean, "low": low, "high": high, "p": p}


def slide_null(signs: np.ndarray, fwd: np.ndarray, equal_row: int, masks: dict, shifts: int = SHIFTS,
               seed: int = 0) -> dict[str, np.ndarray]:
    """In each trial the outcomes are slid by a random whole number of sessions (at least a year, wrapping round)
    and the search for the best mix is repeated. Returns, per span, the best-mix-minus-equal-trust gap in each
    trial: what the search finds when the views carry no information about the outcomes."""
    rng = np.random.default_rng(seed)
    days = fwd.shape[0]
    gaps = {name: [] for name in masks}
    for _ in range(shifts):
        k = int(rng.integers(MIN_SHIFT, days - MIN_SHIFT))
        rolled = np.roll(fwd, k, axis=0)
        pay = payoff_by_day(signs, rolled)
        for name, mask in masks.items():
            ok = mask & np.isfinite(pay).all(axis=0)
            if ok.sum() < 30:
                continue
            means = pay[:, ok].mean(axis=1)
            gaps[name].append(float(means.max() - means[equal_row]))
    return {k: np.array(v) for k, v in gaps.items()}


def study(arrays: dict, shifts: int = SHIFTS, random_draws: int = RANDOM_MIXES) -> dict:
    cols = [i for i, a in enumerate(arrays["advisors"]) if a != "news"]
    names = [arrays["advisors"][i] for i in cols]
    n = len(cols)
    f = arrays["fwd"]
    masks = span_masks(arrays["days"])

    equal = np.full((1, n), 1 / n)
    singles = np.eye(n)
    grid = grid_mixes(n, floor=0.0)        # no minimum: the ceiling must include trusting one advisor alone
    rand = random_mixes(n, random_draws)
    book = np.vstack([equal, singles, grid, rand])
    i_equal, i_single, i_grid, i_rand = 0, slice(1, 1 + n), slice(1 + n, 1 + n + len(grid)), slice(1 + n + len(grid), None)

    pay, brier = mix_scores(arrays, book, cols)

    live = L.run_learner(arrays, "live", advisor_cols=cols)["weights"]
    live_sign = np.where(np.abs(np.einsum("tsa,ta->ts", arrays["views"][:, :, cols], live)) >= SILENT,
                         np.sign(np.einsum("tsa,ta->ts", arrays["views"][:, :, cols], live)), 0.0)[None].astype(np.float32)
    live_pay = payoff_by_day(live_sign, f)[0]
    live_brier = L.forecast_scores(arrays, live, cols)["brier_day"]

    tune_pay = pay[:, masks["tune"] & np.isfinite(pay).all(axis=0)].mean(axis=1)
    pick = int(np.argmax(tune_pay[i_grid])) + i_grid.start         # best mix on the tuning years, by payoff
    equal_row = 0
    out = {"advisors": names, "mixes_searched": int(len(grid)), "random_mixes": int(len(rand)),
           "slid_trials": shifts, "min_shift_sessions": MIN_SHIFT,
           "tune_pick": {"weights": dict(zip(names, np.round(book[pick], 3).tolist()))}, "spans": {}}
    null = slide_null(signs_of(arrays, np.vstack([equal, grid]), cols), f, 0, masks, shifts)

    for name, mask in masks.items():
        ok_pay = mask & np.isfinite(pay).all(axis=0)
        mean_pay = pay[:, ok_pay].mean(axis=1)
        mean_brier = brier[:, mask & np.isfinite(brier).all(axis=0)].mean(axis=1)
        live_ok = mask & np.isfinite(live_pay) & np.isfinite(live_brier)
        row = {"days": int(ok_pay.sum()),
               "equal": {"payoff": float(mean_pay[0]), "brier": float(mean_brier[0])},
               "live": {"payoff": float(live_pay[live_ok].mean()), "brier": float(live_brier[live_ok].mean())}}
        random_pay = mean_pay[i_rand]
        row["random_mixes"] = {"payoff_median": float(np.median(random_pay)),
                               "payoff_5th": float(np.percentile(random_pay, 5)),
                               "payoff_95th": float(np.percentile(random_pay, 95)),
                               "equal_beats": float((random_pay < mean_pay[0]).mean()),
                               "live_beats": float((random_pay < row["live"]["payoff"]).mean())}
        single = {a: float(mean_pay[1 + k]) for k, a in enumerate(names)}
        row["single_advisors"] = {"payoff": single, "average": float(np.mean(list(single.values()))),
                                  "best": max(single, key=single.get), "best_payoff": max(single.values())}
        best = int(np.argmax(mean_pay[i_grid])) + i_grid.start
        gap = float(mean_pay[best] - mean_pay[0])
        luck = null.get(name, np.array([]))
        row["best_mix_in_hindsight"] = {
            "weights": dict(zip(names, np.round(book[best], 3).tolist())), "payoff": float(mean_pay[best]),
            "headroom_over_equal": gap,
            "luck_headroom_median": float(np.median(luck)) if len(luck) else None,
            "luck_headroom_95th": float(np.percentile(luck, 95)) if len(luck) else None,
            "p_against_luck": float((1 + (luck >= gap).sum()) / (1 + len(luck))) if len(luck) else None}
        row["live_minus_equal"] = _gap_row(np.where(live_ok, live_pay - pay[0], np.nan)[mask])
        out["spans"][name] = row

    # what a one-off choice on the tuning years could really have won on the later years
    later = masks["holdout"]
    diff = np.where(np.isfinite(pay[pick]) & np.isfinite(pay[0]), pay[pick] - pay[0], np.nan)
    out["tune_pick"]["holdout_minus_equal"] = _gap_row(diff[later])
    out["tune_pick"]["holdout_payoff"] = float(np.nanmean(pay[pick][later]))
    out["tune_pick"]["equal_holdout_payoff"] = float(np.nanmean(pay[0][later]))
    return out


def sentence(result: dict) -> str:
    """The finding in one plain sentence, from the numbers only."""
    h = result["spans"]["all"]["best_mix_in_hindsight"]
    t = result["tune_pick"]["holdout_minus_equal"]
    verdict = "no more than luck" if h["p_against_luck"] is not None and h["p_against_luck"] > 0.05 else "more than luck"
    later = ("a mix chosen on the tuning years did not clearly beat equal trust on the later years"
             if not (np.isfinite(t["low"]) and t["low"] > 0) else
             "a mix chosen on the tuning years beat equal trust on the later years")
    return (f"The best fixed mix in hindsight beats equal trust by {h['headroom_over_equal'] * 100:.2f} points per "
            f"20 sessions, {verdict} (luck alone finds {h['luck_headroom_median'] * 100:.2f}); {later}.")


def run(path: Path | None = None) -> dict:
    started = time.time()
    opens, closes, meta = prices.load()
    arrays = L.build_arrays(bt.precompute_views(closes, "2007-01-01"), closes)
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "prices_sha256": meta.get("sha256"), "prices_through": meta.get("last"),
           "payoff_means": "mean over days of the average over the five stocks of (sign of the combined view x the "
                           "stock's next-20-session return against cash)",
           **study(arrays)}
    out["sentence"] = sentence(out)
    out["runtime_seconds"] = round(time.time() - started, 1)
    out = _clean(out)
    path = path or HEADROOM_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out
