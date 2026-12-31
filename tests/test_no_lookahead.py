"""未来函数检查：把数据截断到 T 日，因子值必须与全量数据算出的 T 日因子完全一致。"""
import numpy as np
import pandas as pd
import pytest

from ashare_quant.config import load_config
from ashare_quant.factors.registry import compute_factors
from ashare_quant.synth import make_synthetic_dataset


@pytest.fixture(scope="module")
def synthetic_cfg():
    cfg = load_config(None)
    cfg["data"]["source"] = "synthetic"
    cfg["data"]["end_date"] = "2026-12-26"
    cfg["backtest"]["start_date"] = "2025-10-01"
    cfg["backtest"]["warmup_start"] = "2025-01-01"
    return cfg


@pytest.fixture(scope="module")
def full_ds(synthetic_cfg):
    return make_synthetic_dataset(synthetic_cfg)


def _truncate(ds, cutoff: pd.Timestamp):
    ds2 = make_synthetic_dataset.__wrapped__ if hasattr(make_synthetic_dataset, "__wrapped__") else None
    import copy

    t = copy.copy(ds)
    t.bars = ds.bars[ds.bars["date"] <= cutoff.strftime("%Y-%m-%d")].reset_index(drop=True)
    t.calendar = ds.calendar[ds.calendar <= cutoff]
    t.events = ds.events[ds.events["date"] <= cutoff.strftime("%Y-%m-%d")].reset_index(drop=True)
    t.ths_industry = ds.ths_industry[ds.ths_industry["date"] <= cutoff.strftime("%Y-%m-%d")].reset_index(drop=True)
    return t


def test_factors_pit_consistent(synthetic_cfg, full_ds):
    cutoff = full_ds.calendar[-40]
    full = compute_factors(synthetic_cfg, full_ds)
    trunc = compute_factors(synthetic_cfg, _truncate(full_ds, cutoff))
    # 至少预热足够天数后比较
    dates = trunc.factors["vol_20"].index[60:]
    assert len(dates) > 5
    for name, panel in trunc.factors.items():
        a = panel.loc[dates].astype(float)
        b = full.factors[name].reindex(index=dates, columns=a.columns).astype(float)
        if a.notna().sum().sum() == 0 and b.notna().sum().sum() == 0:
            continue
        mask = a.notna() & b.notna()
        assert mask.sum().sum() > 0, name
        diff = (a - b).abs().where(mask)
        assert float(np.nanmax(diff.values)) < 1e-4, f"{name} 在 T 日的值与截断数据不一致，疑似使用未来数据"


def test_future_price_perturbation_does_not_change_past(synthetic_cfg, full_ds):
    cutoff = full_ds.calendar[-40]
    full = compute_factors(synthetic_cfg, full_ds)
    import copy

    ds2 = copy.copy(full_ds)
    bars = full_ds.bars.copy()
    future_mask = bars["date"] > cutoff.strftime("%Y-%m-%d")
    rng = np.random.default_rng(7)
    for col in ["open", "high", "low", "close", "amount", "volume"]:
        bars.loc[future_mask, col] = bars.loc[future_mask, col] * rng.uniform(0.5, 2.0, size=future_mask.sum())
    ds2.bars = bars
    pert = compute_factors(synthetic_cfg, ds2)
    date = cutoff
    for name in ["vol_20", "speed_5", "close_pos_5", "atr_ratio_14", "max_drawdown_60", "rel_strength_20"]:
        a = full.factors[name].loc[date].astype(float)
        b = pert.factors[name].loc[date].astype(float)
        m = a.notna() & b.notna()
        if m.sum() > 10:
            assert np.allclose(a[m], b[m], atol=1e-5), f"{name} 在 {date.date()} 被未来价格影响"


def test_event_factor_only_uses_announced_events(synthetic_cfg, full_ds):
    cutoff = full_ds.calendar[-40]
    full = compute_factors(synthetic_cfg, full_ds)
    trunc = compute_factors(synthetic_cfg, _truncate(full_ds, cutoff))
    a = trunc.factors["event_score"].loc[cutoff].astype(float)
    b = full.factors["event_score"].loc[cutoff].astype(float)
    m = a.notna() & b.notna()
    assert np.allclose(a[m], b[m], atol=1e-5)
