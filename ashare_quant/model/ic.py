"""因子检验：IC / RankIC / ICIR、五分位分层多空收益。

时点约束：因子值在 T 日收盘后可得，远期收益用 T 日收盘到 T+h 日收盘（h 由配置指定），
仅用于检验，不参与选股打分本身。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def forward_returns(close: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    return (close.shift(-horizon) / close - 1.0).astype("float32")


def _rank_corr_rows(x: pd.DataFrame, y: pd.DataFrame) -> pd.Series:
    xr = x.rank(axis=1, pct=False)
    yr = y.rank(axis=1, pct=False)
    xr = xr.where(x.notna() & y.notna())
    yr = yr.where(x.notna() & y.notna())
    mx = xr.mean(axis=1)
    my = yr.mean(axis=1)
    dx = xr.sub(mx, axis=0)
    dy = yr.sub(my, axis=0)
    num = (dx * dy).sum(axis=1, min_count=10)
    den = np.sqrt((dx * dx).sum(axis=1, min_count=10) * (dy * dy).sum(axis=1, min_count=10))
    return num / den.replace(0, np.nan)


def factor_ic(
    factor: pd.DataFrame,
    close: pd.DataFrame,
    eligible: pd.DataFrame | None = None,
    horizon: int = 5,
    min_stocks: int = 30,
) -> pd.Series:
    fwd = forward_returns(close, horizon)
    f = factor.reindex(index=fwd.index, columns=fwd.columns)
    if eligible is not None:
        el = eligible.reindex(index=fwd.index, columns=fwd.columns).fillna(False)
        f = f.where(el)
        fwd = fwd.where(el)
    valid = f.notna() & fwd.notna()
    n = valid.sum(axis=1)
    ic = _rank_corr_rows(f, fwd)
    return ic.where(n >= min_stocks)


def ic_summary(ic: pd.Series) -> dict[str, Any]:
    ic = ic.dropna()
    if not len(ic):
        return {"n_days": 0, "rank_ic_mean": np.nan, "rank_ic_std": np.nan, "icir": np.nan,
                "t_stat": np.nan, "positive_rate": np.nan}
    mean, std = float(ic.mean()), float(ic.std(ddof=1))
    icir = mean / std if std > 0 else np.nan
    return {
        "n_days": int(len(ic)),
        "rank_ic_mean": mean,
        "rank_ic_std": std,
        "icir": icir,
        "t_stat": float(icir * np.sqrt(len(ic))) if np.isfinite(icir) else np.nan,
        "positive_rate": float((ic > 0).mean()),
    }


def quintile_returns(
    factor: pd.DataFrame,
    close: pd.DataFrame,
    eligible: pd.DataFrame | None = None,
    horizon: int = 5,
    n_groups: int = 5,
) -> pd.DataFrame:
    """逐日按因子值分位数分组，返回各组平均远期收益（日度均值）。"""
    fwd = forward_returns(close, horizon)
    f = factor.reindex(index=fwd.index, columns=fwd.columns)
    if eligible is not None:
        el = eligible.reindex(index=fwd.index, columns=fwd.columns).fillna(False)
        f = f.where(el)
        fwd = fwd.where(el)
    rows = []
    for dt in f.index:
        fv = f.loc[dt].dropna()
        if len(fv) < n_groups * 5:
            continue
        rv = fwd.loc[dt].reindex(fv.index)
        v = rv.dropna()
        if len(v) < n_groups * 5:
            continue
        try:
            q = pd.qcut(f.loc[dt, v.index].rank(method="first"), n_groups, labels=False)
        except ValueError:
            continue
        g = v.groupby(q).mean()
        g["long_short"] = g.get(n_groups - 1, np.nan) - g.get(0, np.nan)
        g["date"] = dt
        rows.append(g)
    if not rows:
        return pd.DataFrame(columns=list(range(n_groups)) + ["long_short", "date"])
    out = pd.DataFrame(rows).set_index("date").sort_index()
    return out


def quintile_summary(q: pd.DataFrame, horizon: int = 5) -> dict[str, Any]:
    if q is None or not len(q):
        return {}
    periods_per_year = 252.0 / max(horizon, 1)
    grp_cols = [c for c in q.columns if isinstance(c, (int, np.integer))]
    out = {"group_mean": {}, "long_short_mean": float(q["long_short"].mean()),
           "long_short_annualized": float(q["long_short"].mean() * periods_per_year),
           "long_short_win_rate": float((q["long_short"] > 0).mean()),
           "long_short_sharpe": float(q["long_short"].mean() / q["long_short"].std(ddof=1) * np.sqrt(periods_per_year))
           if q["long_short"].std(ddof=1) > 0 else np.nan}
    for c in grp_cols:
        out["group_mean"][int(c) + 1] = float(q[c].mean())
    return out
