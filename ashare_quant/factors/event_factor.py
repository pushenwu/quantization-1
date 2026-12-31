"""事件驱动因子：事件表 → 方向 × 强度 × 时间衰减 → 每日个股事件冲击分。

时点约束（point-in-time）：
  - 事件日期一律取公告日期/上榜日/解禁日/变动日期（公开可得时点），绝不用报告期。
  - T 日收盘后的信号只汇总 date <= T 的事件；事件在公告日下一个交易日起开始计分
    （公告日若为交易日，视为当日收盘前/盘后已公开，用 T 日收盘信号在 T+1 成交）。
  - 每类事件单独成分子分，便于归因。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EVENT_WEIGHTS = {
    "earnings_forecast": 1.0,
    "earnings_express": 0.8,
    "repurchase": 0.6,
    "restricted_release": 0.5,
    "lhb": 0.5,
    "dividend": 0.4,
    "management_change": 0.4,
}

FAMILY_OF_CATEGORY = {
    "earnings_forecast": "earnings",
    "earnings_express": "earnings",
    "repurchase": "capital",
    "restricted_release": "capital",
    "management_change": "capital",
    "lhb": "attention",
    "dividend": "dividend",
}


def compute_event_factors(
    events: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    codes: list[str],
    half_life_days: float = 10.0,
) -> dict[str, pd.DataFrame]:
    dates = pd.DatetimeIndex(calendar)
    n_days, n_codes = len(dates), len(codes)
    code_pos = {c: i for i, c in enumerate(codes)}

    panels = {
        "event_score": np.zeros((n_days, n_codes), dtype=np.float32),
        "event_earnings": np.zeros((n_days, n_codes), dtype=np.float32),
        "event_capital": np.zeros((n_days, n_codes), dtype=np.float32),
        "event_attention": np.zeros((n_days, n_codes), dtype=np.float32),
        "event_dividend": np.zeros((n_days, n_codes), dtype=np.float32),
    }
    if events is None or not len(events):
        return {
            k: pd.DataFrame(v, index=dates, columns=codes) for k, v in panels.items()
        }

    ev = events.copy()
    ev["date"] = pd.to_datetime(ev["date"], errors="coerce")
    ev = ev.dropna(subset=["date", "code"])
    ev["code"] = ev["code"].astype(str).str.zfill(6)
    ev = ev[ev["code"].isin(code_pos)]
    if not len(ev):
        return {k: pd.DataFrame(v, index=dates, columns=codes) for k, v in panels.items()}

    # 事件在交易日历中的起始位置：公告日当天或之后第一个交易日
    ev["pos"] = dates.searchsorted(ev["date"].values, side="left")
    ev = ev[(ev["pos"] < n_days)]
    # 严格按配置半衰期衰减：贡献 = 0.5^(k / half_life)，截断在 10 个半衰期后（已 <0.1%）
    horizon = int(min(n_days, max(5, round(half_life_days * 10))))
    decay = 0.5 ** (1.0 / max(half_life_days, 1e-6))
    ramp = np.power(decay, np.arange(horizon, dtype=np.float32))

    val = ev["direction"].astype(float).values * ev["strength"].astype(float).clip(0, 1).values
    cats = ev["category"].astype(str).values
    positions = ev["pos"].astype(int).values
    cols = ev["code"].map(code_pos).astype(int).values

    total = panels["event_score"]
    for i in range(len(ev)):
        p, c = positions[i], cols[i]
        k = min(horizon, n_days - p)
        if k <= 0:
            continue
        contrib = (val[i] * ramp[:k]).astype(np.float32)
        total[p:p + k, c] += contrib * EVENT_WEIGHTS.get(cats[i], 0.5)
        fam = FAMILY_OF_CATEGORY.get(cats[i])
        if fam:
            panels[f"event_{fam}"][p:p + k, c] += contrib

    return {k: pd.DataFrame(v, index=dates, columns=codes) for k, v in panels.items()}
