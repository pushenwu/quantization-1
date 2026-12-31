"""涨速类因子（日线近似；若接入分钟线可替换为分时段涨速）。

时点约束：全部使用 T 日及之前的价格。T 日收盘后计算信号，T+1 开盘/次日成交。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_speed_factors(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    close = panels["close"].ffill()
    high = panels["high"]
    low = panels["low"]
    open_ = panels["open"]
    amount = panels["amount"]
    volume = panels["volume"]

    out: dict[str, pd.DataFrame] = {}
    ret_1 = close.pct_change(1, fill_method=None)
    ret_3 = close / close.shift(3) - 1.0
    ret_5 = close / close.shift(5) - 1.0
    ret_10 = close / close.shift(10) - 1.0
    ret_20 = close / close.shift(20) - 1.0
    out["speed_1"] = ret_1.astype("float32")
    out["speed_3"] = ret_3.astype("float32")
    out["speed_5"] = ret_5.astype("float32")
    out["speed_10"] = ret_10.astype("float32")
    out["speed_20"] = ret_20.astype("float32")

    prev_ret_5 = (close.shift(5) / close.shift(10) - 1.0)
    out["speed_accel"] = (ret_5 - prev_ret_5).astype("float32")

    hi5 = high.rolling(5, min_periods=3).max()
    lo5 = low.rolling(5, min_periods=3).min()
    out["close_pos_5"] = ((close - lo5) / (hi5 - lo5).replace(0, np.nan)).clip(0, 1).astype("float32")

    # 日内涨速近似：当日 (close-open)/open 的 5 日均值；收盘位置 (close-low)/(high-low)
    intraday = (close / open_.replace(0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan)
    out["intraday_strength_5"] = intraday.rolling(5, min_periods=3).mean().astype("float32")
    tail = ((close - low) / (high - low).replace(0, np.nan)).clip(0, 1)
    out["close_position_5"] = tail.rolling(5, min_periods=3).mean().astype("float32")

    vwap = (amount / (volume * 100.0).replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    out["vwap_deviation_5"] = ((close / vwap - 1.0).rolling(5, min_periods=3).mean()).astype("float32")
    return out
