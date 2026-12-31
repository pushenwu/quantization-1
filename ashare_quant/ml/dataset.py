"""神经网络样本构造：特征面板（逐日横截面标准化因子 + 横截面 rank + 市场状态）+ 多尺度未来收益 rank 标签。

时点约束：
  - 特征在 T 日收盘后可得（复用已有因子的逐日横截面标准化结果、逐日横截面 rank、以及只用 ≤T 行情的市场状态），
    不使用任何 T 日之后的数据。
  - 标签在 T 日用到 T+1 开盘至 T+1+h 开盘的价格（与 T+1 开盘成交的口径一致），
    并记录每个标签的“可得日” label_end_idx；训练/验证/测试切分强制要求 label_end_date < 测试起点，
    避免标签窗口跨越训练与测试边界造成前视泄露。
  - 支持多尺度标签（如 5/10/20 日），每个 horizon 独立记录标签可得日。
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
    ys: dict[int, np.ndarray]           # horizon -> (T, N) float32 rank 标签 [-1, 1]
    fwd_rets: dict[int, np.ndarray]     # horizon -> (T, N) 原始未来收益
    label_end_idxs: dict[int, np.ndarray]  # horizon -> (T,) int，标签可得日索引（-1 不可得）
    elig: np.ndarray         # (T, N) bool，T 日可交易股票池
    primary_horizon: int = 5
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def y(self) -> np.ndarray:
        return self.ys[self.primary_horizon]

    @property
    def fwd_ret(self) -> np.ndarray:
        return self.fwd_rets[self.primary_horizon]

    @property
    def label_end_idx(self) -> np.ndarray:
        return self.label_end_idxs[self.primary_horizon]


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


def _market_features(dataset, panels: dict[str, pd.DataFrame], dates: pd.DatetimeIndex) -> tuple[np.ndarray, list[str]]:
    """市场状态特征（逐日为同一标量广播到所有股票），只用 ≤T 数据。"""
    idx = (getattr(dataset, "indices", None) or {}).get("sh000300")
    cols: list[str] = []
    arrs: list[np.ndarray] = []
    if idx is not None and len(idx):
        d = idx.copy()
        d["date"] = pd.to_datetime(d["date"])
        s = d.set_index("date")["close"].astype(float).sort_index()
        s = s.reindex(dates.union(s.index)).sort_index().ffill().reindex(dates)
        r = s.pct_change()
        for w in (20, 60, 120):
            cols.append(f"mkt_ret_{w}")
            arrs.append((s / s.shift(w) - 1.0).fillna(0.0).to_numpy())
        for w in (20, 60, 120):
            ma = s.rolling(w, min_periods=max(w // 2, 5)).mean()
            cols.append(f"mkt_ma_gap_{w}")
            arrs.append((s / ma - 1.0).fillna(0.0).to_numpy())
        cols.append("mkt_vol_20")
        arrs.append((r.rolling(20, min_periods=10).std() * np.sqrt(252.0)).fillna(0.0).to_numpy())
    # 市场宽度与横截面离散度（全市场，仅用 ≤T 行情）
    pct = panels.get("pct_chg")
    if pct is not None:
        adv = (pct / 100.0 > 0).astype(float).where(pct.notna()).mean(axis=1)
        adv = adv.reindex(dates).rolling(20, min_periods=5).mean().fillna(0.5)
        cols.append("mkt_advance_20")
        arrs.append(adv.to_numpy())
    close = panels["close"].astype("float64")
    ret20 = (close / close.shift(20) - 1.0)
    disp = ret20.std(axis=1).reindex(dates).rolling(20, min_periods=5).mean().fillna(0.0)
    cols.append("mkt_dispersion_20")
    arrs.append(disp.to_numpy())
    amount = panels["amount"].astype("float64")
    tot = amount.sum(axis=1)
    tg = (tot.rolling(5, min_periods=3).mean() / tot.rolling(20, min_periods=10).mean() - 1.0)
    tg = tg.reindex(dates).fillna(0.0)
    cols.append("mkt_amount_growth")
    arrs.append(tg.to_numpy())
    if not arrs:
        return np.zeros((len(dates), 0), dtype="float32"), []
    mat = np.vstack([np.asarray(a, dtype="float32") for a in arrs]).T  # (T, M)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return mat, cols


def build_nn_data(
    bundle,
    dataset,
    panels: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
) -> NNData:
    nn_cfg = cfg.get("nn", {})
    fcfg = cfg["factors"]
    primary = int(nn_cfg.get("label_horizon_days", int(fcfg.get("ic_forward_days", 5))))
    horizons = [int(h) for h in nn_cfg.get("label_horizons", [primary])]
    if primary not in horizons:
        horizons = [primary] + horizons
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

    # ---- 原始特征：复用已预处理（MAD 缩尾 + 逐日 z-score + 中性化）的因子面板 ----
    feature_cfg = nn_cfg.get("features")
    names = [f for f in (feature_cfg or list(bundle.factors.keys())) if f in bundle.factors]
    base_blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    add_rank = bool(nn_cfg.get("add_rank_features", False))
    lag_shift = int(nn_cfg.get("feature_lag_days", 0))
    for name in names:
        p = bundle.factors[name]
        if lag_shift:
            p = p.shift(lag_shift)
        df = p.reindex(index=dates, columns=codes).astype("float32")
        arr = np.clip(np.nan_to_num(df.to_numpy(), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
        base_blocks.append(arr)
        feature_names.append(name)
        if add_rank:
            # 逐日横截面 rank（只用当日全市场截面，PIT 安全）
            rk = df.rank(axis=1, pct=True, na_option="keep")
            rk = ((rk - 0.5) * 2.0).astype("float32")
            rk_arr = np.clip(np.nan_to_num(rk.to_numpy(), nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
            base_blocks.append(rk_arr)
            feature_names.append(f"rank_{name}")

    # ---- 市场状态特征（广播） ----
    if bool(nn_cfg.get("add_market_features", False)):
        mat, mcols = _market_features(dataset, panels, dates)
        if mat.shape[1]:
            for k, c in enumerate(mcols):
                base_blocks.append(np.repeat(mat[:, k][:, None], N, axis=1).astype("float32"))
                feature_names.append(c)

    # ---- 行业哑变量 ----
    if bool(nn_cfg.get("use_industry", True)) and dataset.industry_map is not None and len(dataset.industry_map):
        ind = dataset.industry_map.drop_duplicates("code").set_index("code")["industry"].astype(str)
        ind = ind.reindex(codes).fillna("未分类")
        top = ind.value_counts().index[: nn_cfg.get("industry_dummies", 24)].tolist()
        ind_onehot = np.zeros((N, len(top) + 1), dtype="float32")
        for k, c in enumerate(codes):
            v = ind.iloc[k]
            j = top.index(v) if v in top else len(top)
            ind_onehot[k, j] = 1.0
        for j in range(ind_onehot.shape[1]):
            seg = np.zeros((T, N), dtype="float32")
            if lag_shift:
                seg[lag_shift:, :] = ind_onehot[None, :, j]
            else:
                seg[:, :] = ind_onehot[None, :, j]
            base_blocks.append(seg)
        feature_names += [f"ind_{i}" for i in range(ind_onehot.shape[1])]

    F = len(feature_names)
    X = np.empty((T, N, F), dtype="float32")
    for k, block in enumerate(base_blocks):
        X[:, :, k] = block

    # ---- 可交易股票池（PIT） ----
    elig_df = bundle.eligible.reindex(index=dates, columns=codes).fillna(False)
    elig = elig_df.to_numpy(dtype=bool)

    # ---- 多尺度标签：T+1 开盘 → T+1+h 开盘 收益的横截面 rank ----
    ys: dict[int, np.ndarray] = {}
    fwd_rets: dict[int, np.ndarray] = {}
    label_end_idxs: dict[int, np.ndarray] = {}
    for h in horizons:
        fwd_all = forward_open_returns(panels, h)
        fwd_df = fwd_all.reindex(index=dates, columns=codes)
        fwd = fwd_df.to_numpy(dtype="float32")
        label_df = cross_section_rank_label(fwd_df, elig_df)
        ys[h] = label_df.to_numpy(dtype="float32")
        fwd_rets[h] = fwd
        date_pos = np.arange(T)
        end_pos = date_pos + h + 1
        valid_end = end_pos < T
        if valid_end.any():
            # 检查该 horizon 确实对应到数据末尾的有效交易日
            end_ok = np.where(valid_end, end_pos, -1).astype(int)
            # 额外确保未来窗口不越过数据末端（end_pos < T 已保证）
            label_end_idxs[h] = end_ok
        else:
            label_end_idxs[h] = np.full(T, -1, dtype=int)

    meta = {
        "label_horizon_days": primary,
        "label_horizons": horizons,
        "n_features": F,
        "n_factor_features": len(names),
        "n_base_factors": len(names),
        "add_rank_features": add_rank,
        "add_market_features": bool(nn_cfg.get("add_market_features", False)),
        "use_industry": bool(nn_cfg.get("use_industry", True)),
        "train_start_date": str(dates[0].date()),
        "feature_lag_days": lag_shift,
        "execution": "T 收盘信号，T+1 开盘成交；标签=T+1 开盘到 T+1+h 开盘收益的横截面 rank",
    }
    return NNData(
        dates=dates,
        codes=codes,
        feature_names=feature_names,
        X=X,
        ys=ys,
        fwd_rets=fwd_rets,
        label_end_idxs=label_end_idxs,
        elig=elig,
        primary_horizon=primary,
        meta=meta,
    )
