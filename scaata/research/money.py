"""Which rule leaves more money? Judged on growth, in markets HANSEI has never been tried on.

    python -m scaata.research money data     downloads the unseen markets once (research/data/world.csv.gz)
    python -m scaata.research money plan     files the rules and the pass mark (once; it cannot be rewritten)
    python -m scaata.research money run      writes research/money.json

The owner's test is more money than holding. The ideas lab asked about return for risk instead, and an independent
review then found three rules that ended with more money on the same hundred books. Rules found by looking cannot be
proved on the data they were found in, so they are tried here on three sets of prices these rules have not been run on
(an earlier study of a different kind did use the Indian ones):

    india_other   NSE stocks listed too late for the hundred books (today's survivors, like the first set)
    countries     single-country share funds since 1996
    sectors       US sector funds since 1998

The two fund sets matter most: a fund replaces its own failed companies, so nobody picked these with hindsight and
survivors do not flatter them. Cash earns the US Treasury bill rate there. Costs are the Indian ones everywhere.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scaata.config import ROOT_DIR
from scaata.research import baskets as B, ideas

DATA_PATH = ROOT_DIR / "research" / "data" / "world.csv.gz"
PLAN_PATH = ROOT_DIR / "research" / "money_plan.json"
RESULTS_PATH = ROOT_DIR / "research" / "money.json"
COUNTRIES = "EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWU EWW".split()
SECTORS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY".split()
BILL = "^IRX"
INDIA_FROM = "2012-01-01"      # the last date by which an India stock must be listed to join
FLOOR = 0.5
LEVEL = 0.05
BLOCK_WEEKS, DRAWS = 12, 4000
RULES = {"floor": "The live rule, but a stock is never cut below half its share.",
         "rebalance": "Always fully invested; a stock 20% off its equal share is put back. No advisors.",
         "tilt": "Always fully invested, more in the strongest 12-month stocks and less in the weakest."}


def fetch() -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(COUNTRIES + SECTORS + [BILL], start="1996-01-01", auto_adjust=True, progress=False)["Close"]
    raw = raw.dropna(how="all").round(4)
    raw.to_csv(DATA_PATH, compression={"method": "gzip", "mtime": 0})
    return raw


def sets() -> dict[str, tuple[pd.DataFrame, pd.Series | None, str]]:
    """{name: (closes, what cash pays, first day traded)}. Trading starts once a year of prices exists for the views."""
    from scaata.universe import data

    raw = pd.read_csv(data.SNAPSHOT, index_col=0, parse_dates=True).sort_index()
    raw = raw.loc[raw.notna().mean(axis=1) > 0.3]
    late = raw.drop(columns=B.panel().columns).loc[INDIA_FROM:]
    late = late[[c for c in late.columns if late[c].notna().mean() > 0.99]].ffill().dropna()
    world = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True).sort_index()
    bill = world[BILL].ffill() / 100
    out = {"india_other": (late, None)}
    for name, group in (("countries", COUNTRIES), ("sectors", SECTORS)):
        px = world[group].dropna(how="all").ffill().dropna()
        out[name] = (px, bill.reindex(px.index).ffill().fillna(0.0))
    return {k: (px, cash, str(px.index[273].date())) for k, (px, cash) in out.items()}


def plan() -> dict:
    if PLAN_PATH.exists():
        raise FileExistsError(f"{PLAN_PATH.name} is already filed; the rule cannot be rewritten")
    filed = {"filed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rules": RULES, "floor": FLOOR,
             "found_by": "an independent review of the hundred-book results, after seeing them",
             "sets": {k: {"stocks": px.shape[1], "from": start, "to": str(px.index[-1].date())}
                      for k, (px, _, start) in sets().items()},
             "beats_holding": f"grows faster than holding in all three sets, and pooled over them one-sided p below {LEVEL} "
                              f"after Holm's correction for {len(RULES)} rules",
             "beats_live": f"grows faster than the live rule in all three sets, pooled one-sided p below {LEVEL} after "
                           "Holm's correction, and in every set keeps at least half of the live rule's cut in the worst fall",
             "use": "A rule that beats the live rule may be proposed for the live agent; the owner decides."}
    PLAN_PATH.write_text(json.dumps(filed, indent=2), encoding="utf-8")
    return filed


def replay(name: str, px: pd.DataFrame, cash: pd.Series | None, start: str, books: np.ndarray) -> dict:
    live = B.equal_trust_score(B.views(px))
    if name == "tilt":
        return B.simulate(px, books, live, start, target=ideas._targets("tilt", px, books, live), cash_rate=cash)
    if name == "rebalance":
        return B.simulate(px, books, live * 0 + 1, start, cash_rate=cash)
    return B.simulate(px, books, live, start, floor=FLOOR if name == "floor" else 0.0, cash_rate=cash)


def weekly_gap(a: np.ndarray, b: np.ndarray, days: pd.DatetimeIndex) -> pd.Series:
    """How much faster `a` grew than `b` each week, averaged over books (log growth)."""
    gap = (np.diff(np.log(a), axis=0) - np.diff(np.log(b), axis=0)).mean(axis=1)
    return pd.Series(gap, days[1:]).resample("W-FRI").sum()


def growth_test(gap: pd.Series, seed: int = 0) -> dict:
    """Yearly growth gap with a 95% interval from resampled twelve-week blocks, and the chance it is not above zero."""
    x = gap.dropna().values
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(x) - BLOCK_WEEKS + 1, (DRAWS, int(np.ceil(len(x) / BLOCK_WEEKS))))
    total = np.r_[0.0, x.cumsum()]
    means = (total[starts + BLOCK_WEEKS] - total[starts]).mean(axis=1) / BLOCK_WEEKS * 52
    return {"gap": float(x.mean() * 52), "low": float(np.percentile(means, 2.5)),
            "high": float(np.percentile(means, 97.5)), "p": float((means <= 0).mean()), "weeks": len(x)}


def judge(by_set: dict, pooled: dict, rules: dict = RULES) -> dict:
    p = {v: ideas.holm({k: pooled[k][v]["p"] for k in rules}) for v in ("holding", "live")}
    out = {}
    for k in rules:
        ahead = {v: all(s["rules"][k][v]["gap"] > 0 for s in by_set.values()) for v in ("holding", "live")}
        safe = all(s["rules"][k]["protection_kept"] >= 0.5 for s in by_set.values())
        out[k] = {"p_holding": p["holding"][k], "p_live": p["live"][k], "ahead_everywhere": ahead, "keeps_half": safe,
                  "beats_holding": bool(ahead["holding"] and p["holding"][k] < LEVEL),
                  "beats_live": bool(ahead["live"] and p["live"][k] < LEVEL and safe)}
    return out


def run() -> dict:
    if not PLAN_PATH.exists():
        raise FileNotFoundError("File the plan first: python -m scaata.research money plan")
    filed = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if filed["rules"] != RULES or filed["floor"] != FLOOR:
        raise ValueError("the rules in the code are not the ones that were filed")
    return contest(sets(), replay, RULES, filed, RESULTS_PATH)


def contest(markets: dict, replay, rules: dict, filed: dict, path) -> dict:
    """Every rule and the live one on a hundred books in each market, against holding and against the live rule."""
    by_set, gaps = {}, {k: {"holding": [], "live": []} for k in ("live", *rules)}
    for name, (px, cash, start) in markets.items():
        books = np.unique(B.draw(list(px.columns)), axis=0)
        runs = {k: replay(k, px, cash, start, books) for k in ("live", *rules)}
        days, hold = runs["live"]["days"], runs["live"]["hold"]
        fall = {k: float(B.worst_fall(r["curve"]).mean()) for k, r in runs.items()}
        held = float(B.worst_fall(hold).mean())
        rows = {}
        for k, r in runs.items():
            series = {"holding": weekly_gap(r["curve"], hold, days), "live": weekly_gap(r["curve"], runs["live"]["curve"], days)}
            for v, s in series.items():
                gaps[k][v].append(s)
            rows[k] = {**{v: growth_test(s) for v, s in series.items()}, "growth": float(B.cagr(r["curve"], days).mean()),
                       "worst_fall": fall[k], "invested": float(r["invested"].mean()),
                       "protection_kept": float((fall[k] - held) / (fall["live"] - held)) if fall["live"] > held else 0.0}
        by_set[name] = {"books": len(books), "from": str(days[0].date()), "to": str(days[-1].date()),
                        "holding": {"growth": float(B.cagr(hold, days).mean()), "worst_fall": held}, "rules": rows}
    pooled = {k: {v: growth_test(pd.concat(s, axis=1).mean(axis=1)) for v, s in g.items()} for k, g in gaps.items()}
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "plan_filed_utc": filed["filed_utc"],
              "sets": by_set, "pooled": pooled, "verdict": judge(by_set, pooled, rules)}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def show(report: dict) -> None:
    for name, s in report["sets"].items():
        print(f"{name} ({s['books']} books, {s['from']} to {s['to']}): holding grew {s['holding']['growth']:+.1%}, "
              f"worst fall {s['holding']['worst_fall']:.0%}")
        for k, r in s["rules"].items():
            print(f"   {k:<10} grew {r['growth']:+.1%}  worst fall {r['worst_fall']:.0%}  invested {r['invested']:.0%}  vs holding "
                  f"{r['holding']['gap']:+.2%} ({r['holding']['low']:+.2%}..{r['holding']['high']:+.2%})  vs live "
                  f"{r['live']['gap']:+.2%} ({r['live']['low']:+.2%}..{r['live']['high']:+.2%})  protection kept {r['protection_kept']:.0%}")
    print("pooled")
    for k, g in report["pooled"].items():
        print(f"   {k:<10} " + "  ".join(f"vs {v} {t['gap']:+.2%} ({t['low']:+.2%}..{t['high']:+.2%}) p {t['p']:.3f}" for v, t in g.items()))
    for k, v in report["verdict"].items():
        print(k, v)
