import pandas as pd

from ashare_quant.data.events import (
    _norm_dividend,
    _norm_earnings_express,
    _norm_earnings_forecast,
    _norm_lhb,
    _norm_repurchase,
)
from ashare_quant.factors.event_factor import compute_event_factors


def test_earnings_forecast_uses_announcement_date():
    raw = pd.DataFrame({
        "股票代码": ["000001", "000002", "000003"],
        "预告类型": ["预增", "首亏", "不确定"],
        "业绩变动幅度": [80.0, -120.0, 10.0],
        "公告日期": ["2024-01-30", "2024-01-31", "2024-02-01"],
    })
    out = _norm_earnings_forecast(raw)
    assert len(out) == 2
    assert out.iloc[0]["date"] == "2024-01-30"
    assert out.iloc[0]["direction"] == 1.0
    assert out.iloc[1]["direction"] == -1.0
    assert (out["strength"] <= 1).all() and (out["strength"] >= 0).all()


def test_express_and_repurchase_and_lhb_and_dividend():
    raw = pd.DataFrame({"股票代码": ["600000"], "净利润-同比增长": [50.0], "公告日期": ["2024-02-20"]})
    out = _norm_earnings_express(raw)
    assert len(out) == 1 and out.iloc[0]["direction"] == 1.0

    raw = pd.DataFrame({"股票代码": ["600000"], "最新公告日期": ["2024-03-01"], "占最新总股本比例-上限": [5.0]})
    out = _norm_repurchase(raw)
    assert len(out) == 1 and out.iloc[0]["direction"] == 1.0

    raw = pd.DataFrame({"代码": ["600000"], "上榜日": ["2024-03-05"], "净买额占总成交比": [12.0]})
    out = _norm_lhb(raw)
    assert len(out) == 1 and out.iloc[0]["direction"] == 1.0

    raw = pd.DataFrame({"代码": ["600000"], "预案公告日": ["2024-03-10"], "现金分红-股息率": [0.02],
                        "送转股份-送转总比例": [0.0]})
    out = _norm_dividend(raw)
    assert len(out) == 1 and out.iloc[0]["direction"] == 1.0


def test_event_score_respects_announcement_date():
    cal = pd.bdate_range("2024-01-02", periods=40)
    events = pd.DataFrame({
        "date": ["2024-01-10"],
        "code": ["000001"],
        "category": ["earnings_forecast"],
        "sub_type": ["预增"],
        "direction": [1.0],
        "strength": [1.0],
        "source": ["test"],
    })
    panels = compute_event_factors(events, cal, ["000001", "000002"], half_life_days=5)
    s = panels["event_score"]["000001"]
    # 公告日之前必须为 0
    assert (s.loc[: "2024-01-09"] == 0).all()
    # 公告日当天开始为正，且随时间衰减
    assert s.loc["2024-01-10"] > 0
    assert s.loc["2024-01-12"] < s.loc["2024-01-10"]
    assert (panels["event_score"]["000002"] == 0).all()
