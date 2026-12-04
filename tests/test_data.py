import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from newsselect import data  # noqa: E402
from newsselect.llm import parse_events  # noqa: E402


def test_alias_validation():
    assert data.mentions("AAPL", "Apple beats estimates")
    assert data.mentions("T", "AT&T raises dividend")
    assert not data.mentions("T", "The market rose")          # single-letter ticker noise
    assert not data.mentions("V", "Verizon Connect launches")  # 'V' is Visa
    assert data.mentions("V", "Shares of Visa (V) rose")
    assert not data.mentions("AAPL", "Pineapple prices soar")  # word boundary
    assert data.mentions("META", "Facebook parent Meta Platforms")


def test_make_lead_falls_back_to_body():
    assert data.make_lead("T", "T", "Body text here") == "Body text here"
    assert data.make_lead("T", "Desc", "Body") == "Desc"


def test_session_assignment_no_lookahead():
    prices = pd.DataFrame({"date": pd.to_datetime(["2023-03-01", "2023-03-02", "2023-03-03"]), "ticker": "SPY",
                           "open": 1, "close": 1, "adj_close": 1, "volume": 1})
    cal = data.trading_calendar(prices)
    news = pd.DataFrame({"published": pd.to_datetime([
        "2023-03-01 14:29:00", "2023-03-01 14:31:00", "2023-03-02 22:00:00"], utc=True)})
    out = data.assign_sessions(news, cal)
    # 09:29 ET -> same day's session; 09:31 ET -> next session; evening -> next session
    assert list(out.session.dt.strftime("%m-%d")) == ["03-01", "03-02", "03-03"]
    assert (out.hours_before_open >= 0).all()


def test_market_panel_features_use_only_past():
    d = pd.bdate_range("2023-01-02", periods=30)
    close = np.linspace(100, 130, 30)
    prices = pd.concat([pd.DataFrame({"date": d, "ticker": t, "open": close - 1, "close": close,
                                      "adj_close": close, "volume": 1e6}) for t in ("SPY", "AAA")])
    p = data.market_panel(prices)
    a = p[p.ticker == "AAA"].reset_index(drop=True)
    i = 25
    assert a.ret_1d[i] == pytest.approx(close[i - 1] / close[i - 2] - 1)   # yesterday, not today
    assert a.gap[i] == pytest.approx((close[i] - 1) / close[i - 1] - 1)
    assert a.ret_oc[i] == pytest.approx(close[i] / (close[i] - 1) - 1)


def test_parse_events_validates_citations():
    raw = 'Sure: [{"event": "beat", "type": "earnings", "impact": "positive", "sources": [1, 2]},' \
          ' {"event": "x", "type": "other", "impact": "neutral", "sources": [7]}]'
    ev, ok = parse_events(raw, n_sources=3)
    assert ok and ev[0]["citations_valid"] and not ev[1]["citations_valid"]
    assert parse_events("no json here", 3) == ([], False)
