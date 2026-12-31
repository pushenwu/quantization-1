"""因子预处理：去极值(MAD) → 标准化(z-score) → 市值/行业中性化。

时点约束：
  - 所有预处理都是逐日横截面操作（只用 T 日当天所有个股的因子值），不跨日期使用未来信息。
  - 市值代理使用“20 日平均成交额的对数”（纯历史行情可得），避免用最新总股本倒推历史市值
    而引入前视偏差；行业分类使用静态映射（快照口径，见 README 已知局限）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize_mad(df: pd.DataFrame, k: float = 5.0) -> pd.DataFrame:
    """按行（截面）做 MAD 去极值：中位数 ± k * 1.4826 * MAD 缩尾。"""
    med = df.median(axis=1)
    mad = (df.sub(med, axis=0)).abs().median(axis=1) * 1.4826
    upper = med + k * mad
    lower = med - k * mad
    # MAD=0 的稀疏因子（如事件冲击分大多数为 0）退化为 1%/99% 分位缩尾
    q_hi = df.quantile(0.99, axis=1)
    q_lo = df.quantile(0.01, axis=1)
    upper = upper.where(mad > 0, q_hi)
    lower = lower.where(mad > 0, q_lo)
    return df.clip(lower=lower, upper=upper, axis=0)


def zscore(df: pd.DataFrame, clip: float = 5.0) -> pd.DataFrame:
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0, np.nan)
    z = df.sub(mean, axis=0).div(std, axis=0)
    return z.clip(-clip, clip)


def neutralize(
    df: pd.DataFrame,
    industry: pd.Series | None = None,
    size: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """逐日横截面中性化：对行业哑变量 + log 成交额市值代理做 OLS，取残差。"""
    z = df.copy()
    vals = z.values.astype("float64")
    ind_vals = None
    size_vals = None
    if industry is not None:
        ind_vals = industry.reindex(z.columns).fillna("未分类").astype(str).values
    if size is not None:
        size_vals = size.reindex(index=z.index, columns=z.columns).values.astype("float64")

    for t in range(vals.shape[0]):
        y = vals[t]
        mask = np.isfinite(y)
        if mask.sum() < 20:
            continue
        yv = y[mask]
        xv = np.zeros(mask.sum())
        if ind_vals is not None:
            ind = ind_vals[mask]
            _, inv, counts = np.unique(ind, return_inverse=True, return_counts=True)
            sums = np.bincount(inv, weights=yv, minlength=len(counts))
            means = sums / counts
            yv = yv - means[inv]
        if size_vals is not None and np.isfinite(size_vals[t][mask]).sum() > 20:
            s = size_vals[t][mask]
            s = np.where(np.isfinite(s), s, np.nanmedian(s))
            if ind_vals is not None:
                ind = ind_vals[mask]
                _, inv, counts = np.unique(ind, return_inverse=True, return_counts=True)
                s_means = np.bincount(inv, weights=s, minlength=len(counts)) / counts
                s = s - s_means[inv]
            xv = s - s.mean()
            denom = (xv * xv).sum()
            if denom > 1e-12:
                beta = (xv * yv).sum() / denom
                yv = yv - beta * xv
        mask_out = np.zeros(len(y), dtype=bool)
        mask_out[mask] = True
        out_row = np.zeros(len(y))
        out_row[mask] = yv
        vals[t] = np.where(mask_out, out_row, np.nan)
    return pd.DataFrame(vals, index=z.index, columns=z.columns)


def preprocess_factor(
    raw: pd.DataFrame,
    industry: pd.Series | None = None,
    size: pd.DataFrame | None = None,
    mad_k: float = 5.0,
    do_neutralize: bool = True,
) -> pd.DataFrame:
    """完整的单因子预处理流程，返回“越大越好”的标准化因子暴露。"""
    z = winsorize_mad(raw.astype("float32"), k=mad_k)
    z = zscore(z)
    if do_neutralize:
        z = neutralize(z, industry=industry, size=size)
        z = zscore(z)
    return z.astype("float32")
