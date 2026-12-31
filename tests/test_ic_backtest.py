import numpy as np
import pandas as pd

from ashare_quant.config import load_config
from ashare_quant.factors.registry import compute_factors
from ashare_quant.model.backtest import limit_thresholds, run_backtest
from ashare_quant.model.ic import factor_ic, ic_summary, quintile_returns, quintile_summary
from ashare_quant.synth import make_synthetic_dataset


def _cfg():
    cfg = load_config(None)
    cfg["data"]["source"] = "synthetic"
    cfg["data"]["end_date"] = "2026-12-26"
    cfg["backtest"]["start_date"] = "2025-10-01"
    cfg["backtest"]["warmup_start"] = "2025-01-01"
    cfg["backtest"]["top_n"] = 10
    cfg["backtest"]["rebalance_days"] = 5
    return cfg


def test_ic_and_quintile_on_synthetic():
    cfg = _cfg()
    ds = make_synthetic_dataset(cfg)
    bundle = compute_factors(cfg, ds, keep_panels=True)
    close = bundle.panels["close"]
    ic = factor_ic(bundle.factors["event_score"], close, bundle.eligible, horizon=5)
    s = ic_summary(ic)
    assert s["n_days"] > 20
    q = quintile_returns(bundle.factors["speed_5"], close, bundle.eligible, horizon=5)
    qs = quintile_summary(q, horizon=5)
    assert "long_short_mean" in qs and np.isfinite(qs["long_short_mean"])


def test_limit_thresholds():
    lim = limit_thresholds(
        pd.Index(["600000", "300001", "688001", "920001", "000001", "300002", "688002"]),
        st_codes={"000001", "300002", "688002"},
    )
    assert lim["600000"] == 10.0
    assert lim["300001"] == 20.0
    assert lim["688001"] == 20.0
    assert lim["920001"] == 30.0
    assert lim["000001"] == 5.0       # 主板 ST 5%
    assert lim["300002"] == 20.0      # 创业板 ST 仍 20%
    assert lim["688002"] == 20.0      # 科创板 ST 仍 20%


def test_backtest_runs_and_is_t_plus_1():
    cfg = _cfg()
    ds = make_synthetic_dataset(cfg)
    bundle = compute_factors(cfg, ds, keep_panels=True)
    res = run_backtest(bundle.composite, bundle.eligible, bundle.panels, ds, cfg)
    assert len(res.equity) > 50
    assert res.metrics["n_trades"] >= 0
    p = res.params
    assert p["start_date"] >= cfg["backtest"]["start_date"]
    # 预热期不得进入净值
    assert res.equity.index[0] >= pd.Timestamp(cfg["backtest"]["start_date"])
    # 首笔交易日在首个信号日之后（T+1）
    if len(res.trades):
        first_signal_day = res.equity.index[0]
        assert pd.Timestamp(res.trades["date"].iloc[0]) > first_signal_day
    # 交易成本必须为正
    if len(res.trades):
        assert (res.trades["fee"] > 0).all()


def test_backtest_costs_reduce_returns():
    cfg = _cfg()
    ds = make_synthetic_dataset(cfg)
    bundle = compute_factors(cfg, ds, keep_panels=True)
    r1 = run_backtest(bundle.composite, bundle.eligible, bundle.panels, ds, cfg)
    cfg2 = _cfg()
    cfg2["backtest"]["commission"] = 0.0
    cfg2["backtest"]["stamp_tax"] = 0.0
    cfg2["backtest"]["slippage"] = 0.0
    r2 = run_backtest(bundle.composite, bundle.eligible, bundle.panels, ds, cfg2)
    assert r2.equity.iloc[-1] >= r1.equity.iloc[-1] - 1e-6


def test_st_daily_is_point_in_time():
    from ashare_quant.factors.registry import compute_eligible

    cfg = _cfg()
    ds = make_synthetic_dataset(cfg)
    bundle = compute_factors(cfg, ds, keep_panels=True)
    elig = bundle.eligible
    code = elig.columns[int(elig.any().values.argmax())]
    dates = elig.index
    st = pd.DataFrame(False, index=dates, columns=elig.columns)
    cutoff = dates[len(dates) // 2]
    st.loc[dates >= cutoff, code] = True
    ds.st_daily = st
    el = compute_eligible(ds, bundle.panels, cfg)
    assert el.loc[dates < cutoff, code].any(), "ST 生效前该股票应可交易"
    assert not el.loc[dates >= cutoff, code].any(), "ST 生效后该股票应被剔除"


def test_stock_basic_cache_normalizes_prefixed_codes(tmp_path):
    from ashare_quant.data.pit import a_share_codes_in_period, fetch_stock_basic

    df = pd.DataFrame({
        "code": ["sh.600083", "sz.000001"],
        "code_name": ["*ST某", "平安银行"],
        "ipoDate": ["1990-01-01", "1991-01-01"],
        "outDate": ["2025-01-01", ""],
        "type": ["1", "1"],
        "status": ["1", "1"],
    })
    meta = tmp_path / "meta"
    meta.mkdir(parents=True)
    df.to_parquet(meta / "stock_basic.parquet", index=False)
    b = fetch_stock_basic(tmp_path)
    assert set(b["code"]) == {"600083", "000001"}
    codes = a_share_codes_in_period(b, "2022-09-01", "2026-12-25")
    assert "600083" in codes and "000001" in codes
