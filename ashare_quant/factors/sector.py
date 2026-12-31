"""行业/板块/概念动量、相对行业强度、板块资金流与市场情绪宽度。

时点约束：
  - 行业动量用行业内成分股当日及历史的等权收益计算（右端为 T），不使用未来数据。
  - 股票→行业映射为当前快照口径（见 README“数据源可用性/已知局限”）。
  - 市场宽度（涨跌家数比、涨停占比）为市场级指标，仅用于报告与情绪仪表盘。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _industry_agg(df: pd.DataFrame, ind_series: pd.Series, how: str = "mean") -> pd.DataFrame:
    """把 date × code 面板按行业聚合为 date × industry。"""
    cols = [c for c in df.columns if c in ind_series.index]
    sub = df[cols]
    mapping = ind_series.reindex(cols).fillna("未分类")
    if how == "mean":
        return sub.T.groupby(mapping.values).mean().T
    if how == "sum":
        return sub.T.groupby(mapping.values).sum().T
    raise ValueError(how)


def _map_back(ind_panel: pd.DataFrame, ind_series: pd.Series, codes: pd.Index) -> pd.DataFrame:
    mapping = ind_series.reindex(codes).fillna("未分类")
    mapped = ind_panel.reindex(columns=mapping.values)
    out = mapped.copy()
    out.columns = list(codes)
    return out


def compute_sector_factors(
    panels: dict[str, pd.DataFrame], industry_map: pd.DataFrame | None
) -> dict[str, pd.DataFrame]:
    close = panels["close"].ffill()
    pct = panels["pct_chg"].astype("float32") / 100.0
    ret = close.pct_change(fill_method=None)
    ret = ret.where(ret.notna(), pct)
    codes = ret.columns

    if industry_map is None or not len(industry_map):
        ind_series = pd.Series("未分类", index=codes)
    else:
        ind_series = industry_map.set_index("code")["industry"].astype(str)
        ind_series = ind_series[~ind_series.index.duplicated()]

    ind_ret = _industry_agg(ret, ind_series, how="mean")
    ind_cum = (1.0 + ind_ret.fillna(0.0)).cumprod()
    ind_mom_5 = ind_cum / ind_cum.shift(5) - 1.0
    ind_mom_20 = ind_cum / ind_cum.shift(20) - 1.0

    out: dict[str, pd.DataFrame] = {}
    out["ind_mom_5"] = _map_back(ind_mom_5.reindex(columns=ind_ret.columns), ind_series, codes).astype("float32")
    out["ind_mom_20"] = _map_back(ind_mom_20.reindex(columns=ind_ret.columns), ind_series, codes).astype("float32")

    stock_mom_20 = close / close.shift(20) - 1.0
    out["rel_strength_20"] = (stock_mom_20 - out["ind_mom_20"]).astype("float32")

    amount = panels["amount"]
    ind_amount = _industry_agg(amount, ind_series, how="sum")
    a5 = ind_amount.rolling(5, min_periods=3).mean()
    a20 = ind_amount.rolling(20, min_periods=10).mean().shift(1)
    ind_amt_g = (a5 / a20.replace(0, np.nan) - 1.0)
    out["ind_amount_growth"] = _map_back(ind_amt_g, ind_series, codes).astype("float32")

    # 板块资金流趋势（行业内成交额 5 日均值 / 20 日均值）
    ind_turn = _industry_agg(panels["turnover"], ind_series, how="mean")
    out["ind_turnover_20"] = _map_back(ind_turn.rolling(20, min_periods=10).mean(), ind_series, codes).astype("float32")
    return out


def market_breadth(panels: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """市场情绪/宽度：涨跌家数、涨停家数占比、全市场成交额（均为日度截面，T 日收盘可得）。"""
    pct = panels["pct_chg"]
    codes = pct.columns
    up = (pct > 0).sum(axis=1)
    down = (pct < 0).sum(axis=1)
    # 涨跌停阈值按其板块规则区分（主板 10%、创业板/科创板 20%、北交所 30%、ST 5%）
    limit = _limit_threshold_series(codes)
    is_limit_up = pct.ge(limit.values[None, :] - 0.5)
    n_limit_up = is_limit_up.sum(axis=1)
    amt = panels["amount"].sum(axis=1)
    df = pd.DataFrame(
        {
            "advance": up,
            "decline": down,
            "advance_ratio": (up / (up + down).replace(0, np.nan)).astype("float32"),
            "limit_up": n_limit_up,
            "limit_up_ratio": (n_limit_up / max(len(codes), 1)).astype("float32"),
            "total_amount": amt.astype("float64"),
        },
        index=panels["pct_chg"].index,
    )
    df["advance_ratio_5"] = df["advance_ratio"].rolling(5, min_periods=1).mean()
    return df


def _limit_threshold_series(codes: pd.Index) -> pd.Series:
    out = []
    for c in codes:
        c = str(c)
        if c.startswith(("300", "301", "688", "689")):
            out.append(20.0)
        elif c.startswith(("4", "8")) or c.startswith("92"):
            out.append(30.0)
        else:
            out.append(10.0)
    return pd.Series(out, index=codes)


def industry_snapshot_from_panels(
    panels: dict[str, pd.DataFrame], industry_map: pd.DataFrame | None
) -> pd.DataFrame:
    """用自身行情聚合出行业动量/资金流快照（不依赖外部板块接口，口径可复现）。"""
    if industry_map is None or not len(industry_map):
        return pd.DataFrame()
    close = panels["close"].ffill()
    ret = close.pct_change(fill_method=None)
    ret = ret.where(ret.notna(), panels["pct_chg"] / 100.0)
    ind_series = industry_map.set_index("code")["industry"].astype(str)
    ind_series = ind_series[~ind_series.index.duplicated()]
    ind_ret = _industry_agg(ret, ind_series, "mean")
    cum = (1.0 + ind_ret.fillna(0.0)).cumprod()
    ind_amt = _industry_agg(panels["amount"], ind_series, "sum")
    rows = []
    for ind in ind_ret.columns:
        c = cum[ind].dropna()
        a = ind_amt[ind].dropna() if ind in ind_amt.columns else pd.Series(dtype=float)
        if len(c) < 21:
            continue
        rows.append({
            "board": ind,
            "date": c.index[-1].strftime("%Y-%m-%d"),
            "mom_5": float(c.iloc[-1] / c.iloc[-6] - 1.0),
            "mom_20": float(c.iloc[-1] / c.iloc[-21] - 1.0),
            "amount_growth": float(a.tail(5).mean() / a.iloc[-21:-1].mean() - 1.0)
            if len(a) >= 21 and a.iloc[-21:-1].mean() > 0 else np.nan,
        })
    out = pd.DataFrame(rows)
    return out.sort_values("mom_20", ascending=False).reset_index(drop=True) if len(out) else out
