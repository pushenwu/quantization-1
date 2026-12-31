"""股价波动分析因子。

所有指标仅用 T 日及之前的开高低收/成交/换手数据；rolling 窗口右端为 T，不使用未来数据。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252.0


def _rolling_corr(x: pd.DataFrame, y: pd.DataFrame, w: int) -> pd.DataFrame:
    mx = x.rolling(w, min_periods=max(5, w // 2)).mean()
    my = y.rolling(w, min_periods=max(5, w // 2)).mean()
    cov = (x * y).rolling(w, min_periods=max(5, w // 2)).mean() - mx * my
    sx = x.rolling(w, min_periods=max(5, w // 2)).std(ddof=0)
    sy = y.rolling(w, min_periods=max(5, w // 2)).std(ddof=0)
    return cov / (sx * sy).replace(0, np.nan)


def compute_volatility_factors(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    close = panels["close"]
    high = panels["high"]
    low = panels["low"]
    open_ = panels["open"]
    amount = panels["amount"]
    volume = panels["volume"]
    turnover = panels["turnover"]
    pct = panels["pct_chg"].astype("float32") / 100.0

    close_ff = close.ffill()
    ret = close_ff.pct_change(fill_method=None)
    # 用交易所公布的涨跌幅覆盖停牌复牌口径上的差异（仍是 T 日可知信息）
    ret = ret.where(ret.notna(), pct)

    out: dict[str, pd.DataFrame] = {}

    out["vol_20"] = (ret.rolling(20, min_periods=12).std() * np.sqrt(ANN)).astype("float32")
    out["vol_60"] = (ret.rolling(60, min_periods=30).std() * np.sqrt(ANN)).astype("float32")
    out["downside_vol_20"] = (
        np.sqrt((ret.clip(upper=0) ** 2).rolling(20, min_periods=12).mean() * ANN)
    ).astype("float32")

    base_vol = ret.rolling(250, min_periods=120).std() * np.sqrt(ANN)
    out["vol_anomaly"] = (out["vol_20"] / base_vol.replace(0, np.nan)).astype("float32")

    # Parkinson & Garman-Klass 波动率（日内极值，只用 T 及以前）
    hl = np.log((high / low).replace(0, np.nan)) ** 2
    park = np.sqrt(hl.rolling(20, min_periods=10).mean() / (4 * np.log(2)) * ANN)
    co = np.log((close_ff / open_.replace(0, np.nan)).replace(0, np.nan))
    gk_inside = 0.5 * hl - (2 * np.log(2) - 1) * (co ** 2)
    gk = np.sqrt(gk_inside.rolling(20, min_periods=10).mean().clip(lower=0) * ANN)
    out["parkinson_20"] = park.astype("float32")
    out["garman_klass_20"] = gk.astype("float32")

    # ATR / close
    prev_close = close_ff.shift(1)
    a = (high - low).abs()
    b = (high - prev_close).abs()
    c = (low - prev_close).abs()
    tr = a.where(a >= b, b)
    tr = tr.where(tr >= c, c)
    out["atr_ratio_14"] = ((tr.rolling(14, min_periods=7).mean() / close_ff) * 100).astype("float32")

    out["skew_20"] = ret.rolling(20, min_periods=12).skew().astype("float32")
    out["kurt_20"] = ret.rolling(20, min_periods=12).kurt().astype("float32")

    # 60 日最大回撤：每个窗口内部计算峰谷回撤，峰只用该窗口内的价格
    dd_min = None
    for lag in range(60):
        peak = close_ff.rolling(60 - lag, min_periods=1).max().shift(lag)
        dd = close_ff.shift(lag) / peak.replace(0, np.nan) - 1.0
        dd_min = dd if dd_min is None else dd_min.where(dd_min <= dd, dd)
    out["max_drawdown_60"] = dd_min.where(close_ff.rolling(60, min_periods=30).count() >= 30).astype("float32")

    out["amplitude_20"] = panels["amplitude"].rolling(20, min_periods=10).mean().astype("float32")

    vol_chg = volume.replace(0, np.nan).pct_change(fill_method=None)
    out["volume_price_corr_20"] = _rolling_corr(ret, vol_chg, 20).astype("float32")
    out["turnover_20"] = turnover.rolling(20, min_periods=10).mean().astype("float32")
    out["turnover_spike"] = (
        turnover.rolling(3, min_periods=2).mean() / turnover.rolling(20, min_periods=10).mean().replace(0, np.nan)
    ).astype("float32")
    out["amount_spike"] = (
        amount / amount.rolling(20, min_periods=10).mean().shift(1).replace(0, np.nan)
    ).astype("float32")
    return out


def add_beta(panels: dict[str, pd.DataFrame], mkt_ret: pd.Series, window: int = 60) -> pd.DataFrame:
    """60 日 Beta（相对全市场等权收益或基准指数收益，由调用方传入）。"""
    ret = panels["close"].ffill().pct_change(fill_method=None)
    m = mkt_ret.reindex(ret.index).astype("float32")
    mx = pd.DataFrame(np.repeat(m.values[:, None], ret.shape[1], axis=1), index=ret.index, columns=ret.columns)
    cov = (ret * mx).rolling(window, min_periods=window // 2).mean() - ret.rolling(window, min_periods=window // 2).mean() * mx.rolling(window, min_periods=window // 2).mean()
    var = (mx * mx).rolling(window, min_periods=window // 2).mean() - mx.rolling(window, min_periods=window // 2).mean() ** 2
    return (cov / var.replace(0, np.nan)).astype("float32")
