"""宽表面板构建：把长表日线转成 date × code 的 float32 面板。

时点约束（point-in-time）：
  - 面板中 T 日的每个值都只来自 T 日及之前的行情（rolling 窗口右端为 T，shift 只向后看）。
  - 停牌日没有 bar，面板里是 NaN；计算收益率与滚动指标前只对 close 做前向填充（ffill），
    不使用未来价格回填（bfill 一律禁止）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FIELDS = ["open", "high", "low", "close", "volume", "amount", "amplitude", "pct_chg", "turnover"]


def build_panels(bars: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    dates = pd.DatetimeIndex(calendar)
    bars = bars.copy()
    bars["date"] = pd.to_datetime(bars["date"])
    panels: dict[str, pd.DataFrame] = {}
    for f in FIELDS:
        if f not in bars.columns:
            continue
        wide = bars.pivot_table(index="date", columns="code", values=f, aggfunc="last")
        wide = wide.reindex(dates)
        panels[f] = wide.astype("float32")
    panels["close_raw_ratio"] = None  # placeholder removed by caller
    del panels["close_raw_ratio"]
    return panels


def market_returns(panels: dict[str, pd.DataFrame]) -> pd.Series:
    """等权全市场日收益（用 T 日 pct_chg 截面均值，仅含 ≤T 信息）。"""
    pct = panels.get("pct_chg")
    if pct is None:
        return pd.Series(0.0, index=panels["close"].index)
    return (pct / 100.0).mean(axis=1).rename("mkt_ret")
