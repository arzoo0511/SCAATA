"""Would selling less leave more money? Every sale costs a flat fee, which a small account feels.

    python -m scaata.research fees plan     files the rules, the stocks and the pass mark (once), before any download
    python -m scaata.research fees data     downloads the three markets once (research/data/abroad.csv.gz)
    python -m scaata.research fees run      writes research/fees.json

A broker charges Rs 15.34 for each stock sold on a day, whatever the size. On a Rs 2,200 holding that is 0.7%, and a
quarter-sized trim pays 2.8%. Earlier tests left it out. Here every rule pays it, at the size it has on today's book,
and two rules that sell less are tried on single stocks from three markets no HANSEI test has used. The stocks were
listed from memory as big companies of about 2000, known losers included, before their prices were downloaded; they are
still companies that kept a listing, which flatters holding.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from scaata.config import INDIA_DP_CHARGE, ROOT_DIR
from scaata.research import baskets as B, ideas, money as M

DATA_PATH = ROOT_DIR / "research" / "data" / "abroad.csv.gz"
PLAN_PATH = ROOT_DIR / "research" / "fees_plan.json"
RESULTS_PATH = ROOT_DIR / "research" / "fees.json"
SLOT = B.SLOT
FEE = INDIA_DP_CHARGE / SLOT                # the flat fee as a share of a slot
MOST = 0.01                                 # a rule that sells less refuses a sale whose flat fee is over 1% of it
MARKETS = {
    "uk": "BARC.L LLOY.L NWG.L HSBA.L STAN.L BP.L SHEL.L VOD.L BT-A.L TSCO.L SBRY.L MKS.L GSK.L AZN.L ULVR.L DGE.L "
          "BATS.L RIO.L AAL.L BA.L RR.L PRU.L AV.L LGEN.L NG.L SSE.L CNA.L KGF.L ITV.L PSON.L".split(),
    "europe": "SAP.DE SIE.DE BAS.DE BAYN.DE DBK.DE CBK.DE DTE.DE BMW.DE VOW3.DE ALV.DE EOAN.DE RWE.DE LHA.DE TKA.DE "
              "MC.PA OR.PA TTE.PA SAN.PA BNP.PA GLE.PA CA.PA ORA.PA AI.PA CS.PA NESN.SW NOVN.SW ROG.SW PHIA.AS "
              "INGA.AS NOKIA.HE".split(),
    "japan": "7203.T 7267.T 7201.T 6758.T 6752.T 6501.T 6502.T 6702.T 6701.T 6753.T 7751.T 7731.T 8306.T 8316.T "
             "8411.T 8604.T 9432.T 9433.T 9501.T 9503.T 9020.T 9022.T 5401.T 4502.T 4503.T 8058.T 8031.T 2914.T "
             "4901.T 6301.T".split()}
FROM, LISTED_BY = "2000-01-01", "2002-01-01"
GLITCH = 0.6                                # a one-day move beyond this in either direction marks a bad price series
RULES = {"frugal": "The live rule, but a sale is skipped when the flat fee is more than 1% of it.",
         "steady": "Always fully invested; a stock 20% off its equal share is put back, with the same limit on sales."}


def plan() -> dict:
    if PLAN_PATH.exists():
        raise FileExistsError(f"{PLAN_PATH.name} is already filed; the rule cannot be rewritten")
    filed = {"filed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rules": RULES,
             "fee_share_of_slot": round(FEE, 6), "most": MOST, "markets": MARKETS,
             "kept": f"stocks listed by {LISTED_BY} whose prices never move more than {GLITCH:.0%} in a day",
             "costs": "every rule and the live rule pay the flat fee on each sale; holding never sells",
             "beats_holding": f"grows faster than holding in all three markets, and pooled one-sided p below {M.LEVEL} "
                              f"after Holm's correction for {len(RULES)} rules",
             "beats_live": f"grows faster than the live rule in all three, pooled one-sided p below {M.LEVEL} after "
                           "Holm's correction, and keeps at least half of the live rule's cut in the worst fall in each",
             "use": "A rule that beats the live rule may be proposed for the live agent; the owner decides."}
    PLAN_PATH.write_text(json.dumps(filed, indent=2), encoding="utf-8")
    return filed


def fetch() -> pd.DataFrame:
    import yfinance as yf

    if not PLAN_PATH.exists():
        raise FileNotFoundError("File the plan first: python -m scaata.research fees plan")
    raw = yf.download([s for m in MARKETS.values() for s in m] + [M.BILL], start=FROM, auto_adjust=True, progress=False)["Close"]
    raw = raw.dropna(how="all").round(4)
    raw.to_csv(DATA_PATH, compression={"method": "gzip", "mtime": 0})
    return raw


def sets() -> dict[str, tuple[pd.DataFrame, pd.Series, str]]:
    raw = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True).sort_index()
    out = {}
    for name, stocks in MARKETS.items():
        px = raw[[s for s in stocks if s in raw]]
        px = px.loc[px.notna().mean(axis=1) > 0.3]
        px = px[[s for s in px if px[s].first_valid_index() is not None
                 and px[s].first_valid_index() < pd.Timestamp(LISTED_BY)]].ffill().dropna()
        px = px.loc[:, px.pct_change().abs().max() < GLITCH]
        out[name] = (px, (raw[M.BILL].ffill() / 100).reindex(px.index).ffill().fillna(0.0), str(px.index[273].date()))
    return out


def replay(name: str, px: pd.DataFrame, cash: pd.Series | None, start: str, books, fee: float = FEE) -> dict:
    live = B.equal_trust_score(B.views(px))
    return B.simulate(px, books, live * 0 + 1 if name == "steady" else live, start, cash_rate=cash, sell_fee=fee,
                      min_sale=0.0 if name == "live" else fee / MOST)


def run() -> dict:
    filed = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if filed["rules"] != RULES or filed["markets"] != MARKETS or filed["fee_share_of_slot"] != round(FEE, 6):
        raise ValueError("the rules in the code are not the ones that were filed")
    return M.contest(sets(), replay, RULES, filed, RESULTS_PATH)
