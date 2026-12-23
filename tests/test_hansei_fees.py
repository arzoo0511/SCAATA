"""The flat fee on a sale, and the rule that sells less because of it."""
import json

import numpy as np
import pandas as pd
import pytest

from scaata.agent import backtest as bt
from scaata.config import INDIA_TICKERS
from scaata.research import baskets as B, fees


def _closes(days=700):
    rng = np.random.default_rng(3)
    steps = rng.normal(0.0002, 0.016, (days, 5))
    return pd.DataFrame(100 * np.cumprod(1 + steps, axis=0), pd.bdate_range("2019-01-01", periods=days), list(INDIA_TICKERS))


def test_the_fast_bench_charges_and_skips_exactly_as_the_real_backtest_does():
    closes = _closes()
    start, setting = "2020-03-02", {"sell_fee": 0.007, "min_sale": 0.7}
    slow = bt.simulate(closes, closes, bt.precompute_views(closes, start), start, None, learning_rate=0, no_borrowing=True, **setting)
    fast = B.simulate(closes, np.arange(5)[None], B.equal_trust_score(B.views(closes)), start, **setting)
    assert fast["curve"][:, 0] == pytest.approx(np.array(slow["curve"]), rel=1e-3)
    sales = [t["rupees"] for t in slow["trades"] if t["rupees"] < 0]
    assert sales and max(sales) < -0.5 * 0.7 * min(slow["curve"]) / 5          # no small sale got through
    plain = B.simulate(closes, np.arange(5)[None], B.equal_trust_score(B.views(closes)), start)
    assert fast["trades"][0] < plain["trades"][0]


def test_the_result_on_file_follows_the_plan_on_file():
    filed = json.loads(fees.PLAN_PATH.read_text(encoding="utf-8"))
    report = json.loads(fees.RESULTS_PATH.read_text(encoding="utf-8"))
    assert filed["rules"] == fees.RULES and filed["filed_utc"] == report["plan_filed_utc"] < report["generated_utc"]
    assert report["verdict"]["frugal"]["beats_live"] and not report["verdict"]["frugal"]["beats_holding"]
    with pytest.raises(FileExistsError):
        fees.plan()
