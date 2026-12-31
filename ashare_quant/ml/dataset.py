"""神经网络样本构造：特征面板（逐日横截面标准化因子）+ 未来 h 日超额收益 rank 标签。

时点约束：
  - 特征在 T 日收盘后可得（复用已有因子的逐日横截面标准化结果），不使用任何 T 日之后的数据。
  - 标签在 T 日用到 T+1 开盘至 T+h+1 开盘的价格（与 T+1 开盘成交的口径一致），
    并记录每个标签的“可得日” label_end_date；训练/验证/测试切分强制要求 label_end_date < 测试起点，
    避免标签窗口跨越训练与测试边界造成前视泄露。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.data.universe import main_board_mask


@dataclass
class NNData:
    dates: pd.DatetimeIndex
    codes: list[str]
    feature_names: list[str]
    X: np.ndarray            # (T, N, F) float32，缺失填 0，已截断到 [-5, 5]
    y: np.ndarray            # (T, N) float32，横截面 rank 标签 [-1, 1]，NaN=不可用
    fwd_ret: np.ndarray      # (T, N) float32，原始未来收益（用于诊断）
    elig: np.ndarray         # (T, N) bool，T 日可交易股票池（main board + 非 ST + 非立案调查 + 流动性）
    label_end_idx: np.ndarray  # (T,) int，标签完全可得时的日期索引（-1 表示不可得）
    meta: dict[str, Any] = field(default_factory=dict)


def forward_open_returns(panels: dict[str, pd.DataFrame], horizon: int, min_periods: int = 1) -> pd.DataFrame:
    """T 日信号 → T+1 开盘买入 → T+1+h 开盘卖出 的未来收益（open 前向填充）。"""
    o = panels["open"].astype("float64").ffill()
    entry = o.shift(-1)
    exit_ = o.shift(-(horizon + 1))
    ret = exit_ / entry - 1.0
    ret = ret.where(entry > 0)
    return ret.astype("float32")


def cross_section_rank_label(fwd: pd.DataFrame, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """逐日横截面 rank 化标签：等权 [-1, 1]（越大越好），只在可交易池内排序。"""
    f = fwd.astype("float64")
    if mask is not None:
        f = f.where(mask.reindex(index=f.index, columns=f.columns).fillna(False))
    ranks = f.rank(axis=1, pct=True, na_option="keep")
    cnt = f.notna().sum(axis=1)
    lab = (ranks - 0.5) * 2.0
    lab = lab.where(cnt.ge(20), np.nan)
    return lab.astype("float32")


def build_nn_data(
    bundle,
    dataset,
    panels: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
) -> NNData:
    nn_cfg = cfg.get("nn", {})
    fcfg = cfg["factors"]
    horizon = int(nn_cfg.get("label_horizon_days", int(fcfg.get("ic_forward_days", 5))))
    u = cfg["data"].get("universe", {})

    close = panels["close"]
    all_dates = pd.DatetimeIndex(close.index)
    train_start = pd.Timestamp(nn_cfg.get("train_start_date", cfg["backtest"].get("warmup_start", "2022-12-01")))
    d0 = int(np.searchsorted(all_dates.values, np.datetime64(train_start), side="left"))
    dates = all_dates[d0:]
    codes = list(close.columns)
    if bool(u.get("main_board_only", False)):
        codes = [c for c in codes if main_board_mask([c], include_002=bool(u.get("main_board_include_002", True)))[0]]
    N = len(codes)
    T = len(dates)

    # ---- 特征：复用已预处理（MAD 缩尾 + 逐日 z-score + 中性化）的因子面板 ----
    feature_cfg = nn_cfg.get("features")
    names = [f for f in (feature_cfg or list(bundle.factors.keys())) if f in bundle.factors]
    F = len(names)
    use_ind = bool(nn_cfg.get("use_industry", True))
    ind_cols: list[str] = []
    ind_onehot = None
    if use_ind and dataset.industry_map is not None and len(dataset.industry_map):
        ind = dataset.industry_map.drop_duplicates("code").set_index("code")["industry"].astype(str)
        ind = ind.reindex(codes).fillna("未分类")
        top = ind.value_counts().index[: nn_cfg.get("industry_dummies", 24)].tolist()
        ind_onehot = np.zeros((N, len(top) + 1), dtype="float32")
        for k, c in enumerate(codes):
            v = ind.iloc[k]
            j = top.index(v) if v in top else len(top)
            ind_onehot[k, j] = 1.0
        ind_cols = [f"ind_{i}" for i in range(ind_onehot.shape[1])]

    lag_shift = int(nn_cfg.get("feature_lag_days", 0))
    X = np.zeros((T, N, F + len(ind_cols)), dtype="float32")
    for k, name in enumerate(names):
        p = bundle.factors[name]
        if lag_shift:
            p = p.shift(lag_shift)
        arr = p.reindex(index=dates, columns=codes).to_numpy(dtype="float32")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        X[:, :, k] = np.clip(arr, -5.0, 5.0)
    if ind_onehot is not None:
        lag = lag_shift
        if lag:
            X[lag:, :, F:] = ind_onehot[None, :, :]
        else:
            X[:, :, F:] = ind_onehot[None, :, :]

    # ---- 可交易股票池（PIT） ----
    elig_df = bundle.eligible.reindex(index=dates, columns=codes).fillna(False)
    elig = elig_df.to_numpy(dtype=bool)

    # ---- 标签：T+1 开盘 → T+1+h 开盘 收益的横截面 rank ----
    fwd_all = forward_open_returns(panels, horizon)
    fwd = fwd_all.reindex(index=dates, columns=codes).to_numpy(dtype="float32")
    fwd_df = pd.DataFrame(fwd, index=dates, columns=codes)
    label_df = cross_section_rank_label(fwd_df, elig_df)
    y = label_df.to_numpy(dtype="float32")

    # 标签可得日索引（相对 data.dates）：label 用到 t+1+h 日的开盘价
    date_pos = np.arange(T)
    end_pos = date_pos + horizon + 1
    valid_end = end_pos < T
    label_end_idx = np.where(valid_end, end_pos, -1).astype(int)

    feature_names = names + ind_cols
    return NNData(
        dates=dates,
        codes=codes,
        feature_names=feature_names,
        X=X,
        y=y,
        fwd_ret=fwd,
        elig=elig,
        label_end_idx=label_end_idx,
        meta={
            "label_horizon_days": horizon,
            "n_features": len(feature_names),
            "n_factor_features": F,
            "use_industry": bool(ind_onehot is not None),
            "train_start_date": str(dates[0].date()),
            "feature_lag_days": lag_shift,
            "execution": "T 收盘信号，T+1 开盘成交；标签=T+1 开盘到 T+1+h 开盘收益的横截面 rank",
        },
    )
