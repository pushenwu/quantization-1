"""低换手组合回测引擎（因果风控叠加）。

与 run_backtest 相同的交易约束（T 日收盘信号、T+1 开盘成交、涨跌停/停牌不可成交、
退市结算、佣金/印花税/滑点、前复权、预热期不入净值），额外支持：

  - 持仓缓冲（buffer_ratio）：已有持仓只要仍在 Top_N * buffer_ratio 名内就继续保留，
    减少为排名小幅波动而做的无效换手；
  - 市场趋势过滤（因果）：指数收盘价低于其 MA(window) 时把目标仓位降到 bear_exposure；
  - 波动率目标（因果）：用策略自身到 T 日为止的过去 window 日已实现波动率缩放仓位
    （目标波动越高仓位越低，只用 T 日及之前的净值，不用未来数据）；
  - 等权 + 目标仓位（剩余现金），单票权重上限 = 目标仓位 / N。

信号日 T 的选股、仓位系数都只用到 ≤T 的收盘信息。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.model.backtest import BacktestResult, _perf_metrics, limit_thresholds
from ashare_quant.model.composite import top_candidates
from ashare_quant.utils import normalize_code


def _index_series(dataset, symbol: str, dates: pd.DatetimeIndex) -> pd.Series | None:
    indices = getattr(dataset, "indices", None) or {}
    bdf = indices.get(symbol)
    if bdf is None or not len(bdf):
        return None
    d = bdf.copy()
    d["date"] = pd.to_datetime(d["date"])
    s = d.set_index("date")["close"].astype(float).sort_index()
    s = s.reindex(dates.union(s.index)).sort_index().ffill()
    return s.reindex(dates)


def compute_exposure_series(
    dates: pd.DatetimeIndex,
    index_close: pd.Series | None,
    pf: dict[str, Any],
) -> pd.Series:
    """纯因果的仓位系数：仅基于指数趋势（不存在策略净值）的部分，返回 [min, 1]。"""
    exp = pd.Series(1.0, index=dates, dtype=float)
    tf = pf.get("trend_filter", {}) or {}
    if tf.get("enabled", False) and index_close is not None:
        win = int(tf.get("ma_window", 120))
        bear = float(tf.get("bear_exposure", 0.5))
        ma = index_close.rolling(win, min_periods=max(win // 2, 5)).mean()
        above = (index_close > ma).fillna(True)
        exp = exp.where(above, bear).astype(float)
    return exp


def run_portfolio_backtest(
    score: pd.DataFrame,
    eligible: pd.DataFrame,
    panels: dict[str, pd.DataFrame],
    dataset,
    cfg: dict[str, Any],
) -> BacktestResult:
    pf = cfg.get("portfolio", cfg.get("backtest", {}))
    bt_start = pd.Timestamp(pf.get("start_date", cfg["backtest"]["start_date"]))
    bt_end = pd.Timestamp(pf.get("end_date", cfg["backtest"]["end_date"]))
    warmup_start = pd.Timestamp(pf.get("warmup_start", cfg["backtest"].get("warmup_start", bt_start)))

    dates = pd.DatetimeIndex(panels["close"].index)
    codes = panels["close"].columns
    open_ = panels["open"].astype("float64").values
    close = panels["close"].ffill().astype("float64").values
    volume = panels["volume"].astype("float64").values
    prev_close = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    sc_panel = score.reindex(index=dates, columns=codes).astype("float64").values
    elig = eligible.reindex(index=dates, columns=codes).fillna(False).astype(bool).values
    base_lim = limit_thresholds(codes).values
    lim = np.tile(base_lim, (len(dates), 1))
    st_daily = getattr(dataset, "st_daily", None)
    if st_daily is not None and len(st_daily):
        stm = st_daily.reindex(index=dates, columns=codes).fillna(False).astype(bool).values
        lim[stm & (lim == 10.0)] = 5.0

    i0 = int(np.searchsorted(dates.values, np.datetime64(warmup_start), side="left"))
    i_warmup_end = int(np.searchsorted(dates.values, np.datetime64(bt_start), side="left"))
    i_end = int(np.searchsorted(dates.values, np.datetime64(bt_end), side="right")) - 1
    if i_end <= i_warmup_end:
        raise ValueError("回测区间没有有效交易日")

    top_n = int(pf.get("top_n", 60))
    rebal = int(pf.get("rebalance_days", 15))
    buffer_ratio = float(pf.get("buffer_ratio", 1.5))
    max_ind_w = float(pf.get("max_industry_weight", 1.0))
    max_per_ind = top_n if max_ind_w >= 1.0 else max(1, int(np.floor(top_n * max_ind_w)))
    commission = float(pf.get("commission", cfg["backtest"].get("commission", 0.00025)))
    min_commission = float(pf.get("min_commission", cfg["backtest"].get("min_commission", 5.0)))
    stamp = float(pf.get("stamp_tax", cfg["backtest"].get("stamp_tax", 0.0005)))
    slippage = float(pf.get("slippage", cfg["backtest"].get("slippage", 0.001)))
    buffer = float(pf.get("limit_buffer", cfg["backtest"].get("limit_buffer", 0.005)))
    capital = float(pf.get("initial_capital", cfg["backtest"].get("initial_capital", 1_000_000.0)))

    tf = pf.get("trend_filter", {}) or {}
    index_close = None
    if tf.get("enabled", False):
        idx_sym = str(tf.get("index", "sh000300"))
        index_close = _index_series(dataset, idx_sym, dates)
        if index_close is None or index_close.notna().sum() < 2:
            raise ValueError(f"趋势过滤已启用但指数 {idx_sym} 不可用，拒绝静默关闭风控")
    trend_exp = compute_exposure_series(dates, index_close, pf).values

    vt = pf.get("vol_target", {}) or {}
    vt_enabled = bool(vt.get("enabled", False))
    vt_target = float(vt.get("target_vol", 0.20))
    vt_window = int(vt.get("window", 20))
    vt_min = float(vt.get("min_exposure", 0.3))
    vt_max = float(vt.get("max_exposure", 1.0))
    min_exposure = float(pf.get("min_exposure", 0.2))
    max_exposure = float(pf.get("max_exposure", 1.0))

    ind_series = None
    if getattr(dataset, "industry_map", None) is not None and len(dataset.industry_map):
        ind_series = dataset.industry_map.drop_duplicates("code").set_index("code")["industry"].astype(str)
        ind_series = ind_series.reindex(codes).fillna("未分类")
    ind_of = ind_series.to_dict() if ind_series is not None else {}
    code_pos = {c: i for i, c in enumerate(codes)}
    delist_idx = np.full(len(codes), len(dates) + 1, dtype=int)
    basic = getattr(dataset, "stock_basic", None)
    if basic is not None and len(basic):
        out_map = dict(zip(basic["code"].map(normalize_code), basic["outDate"].astype(str)))
        for j, c in enumerate(codes):
            od = out_map.get(str(c), "")
            if od and od not in ("", "nan", "None"):
                delist_idx[j] = int(np.searchsorted(dates.values, np.datetime64(od), side="left"))

    cash = capital
    shares: dict[str, float] = {}
    cost_basis: dict[str, float] = {}
    last_price = np.full(close.shape[1], np.nan)
    trades = []
    equity_curve = np.full(len(dates), np.nan)
    realized_pnls: list[float] = []
    turnover_sum = 0.0
    exposure_log: list[dict] = []
    pending: tuple[list[str], float] | None = None
    equity_hist: list[float] = []

    def _can_sell(i: int, j: int) -> bool:
        px, pc = open_[i, j], prev_close[i, j]
        if not np.isfinite(px) or not np.isfinite(pc) or volume[i, j] <= 0:
            return False
        return (px / pc - 1.0) > -(lim[i, j] / 100.0 - buffer)

    def _can_buy(i: int, j: int) -> bool:
        px, pc = open_[i, j], prev_close[i, j]
        if not np.isfinite(px) or not np.isfinite(pc) or volume[i, j] <= 0:
            return False
        return (px / pc - 1.0) < (lim[i, j] / 100.0 - buffer)

    def _open_val(i: int, j: int) -> float:
        px = open_[i, j]
        return float(px) if np.isfinite(px) else float(last_price[j])

    def _record_trade(day_str: str, c: str, side: str, price: float, qty: float, fee: float, reason: str) -> None:
        gross = qty * price
        trades.append({"date": day_str, "code": c, "side": side, "price": round(price, 3),
                       "shares": qty, "amount": round(gross, 2), "fee": round(fee, 2), "reason": reason})

    def _exposure_at(i: int) -> tuple[float, float]:
        """返回 (t 日可用的仓位系数, 波动率缩放)。"""
        base = float(trend_exp[i]) if tf.get("enabled", False) else 1.0
        vs = 1.0
        if vt_enabled and len(equity_hist) >= max(vt_window, 5):
            arr = np.asarray(equity_hist[-(vt_window + 1):], dtype=float)
            rets = arr[1:] / arr[:-1] - 1.0
            vol = float(np.std(rets, ddof=1) * np.sqrt(252.0)) if len(rets) > 1 else np.nan
            if np.isfinite(vol) and vol > 1e-6:
                vs = float(np.clip(vt_target / vol, vt_min, vt_max))
                vs = min(vs, 1.0)
        e = base * vs
        e = float(np.clip(e, min_exposure, max_exposure))
        return e, vs

    def _select_targets(i: int) -> tuple[list[str], float]:
        sc = sc_panel[i]
        mask = elig[i] & np.isfinite(sc)
        if mask.sum() < top_n:
            return [], 1.0
        idx = np.where(mask)[0]
        order = idx[np.argsort(-sc[idx])]
        rank_of = {codes[j]: r for r, j in enumerate(order)}
        keep_limit = int(round(top_n * buffer_ratio))
        chosen: list[str] = []
        ind_count: dict[str, int] = {}

        def _add(c: str) -> bool:
            ind = ind_of.get(c, "未分类")
            if ind_count.get(ind, 0) >= max_per_ind:
                return False
            chosen.append(c)
            ind_count[ind] = ind_count.get(ind, 0) + 1
            return True

        # 1) 已有持仓中仍在缓冲排名内且可交易的继续保留（受行业权重上限约束）
        for c in sorted([c for c in shares.keys() if c in rank_of and rank_of[c] < keep_limit], key=lambda x: rank_of[x]):
            if len(chosen) >= top_n:
                break
            _add(c)
        # 2) 用排名最靠前的新候选补足（受行业权重上限约束）
        chosen_set = set(chosen)
        for j in order:
            if len(chosen) >= top_n:
                break
            c = codes[j]
            if c not in chosen_set and _add(c):
                chosen_set.add(c)
        e, _ = _exposure_at(i)
        return chosen, e

    for i in range(i_warmup_end, i_end + 1):
        if pending is not None:
            targets, exposure = pending
            pending = None
            tset = set(targets)
            n_target = len(targets)
            day_str = dates[i].strftime("%Y-%m-%d")
            if n_target:
                # 1) 卖出不在目标中的持仓
                for c in list(shares.keys()):
                    if c in tset:
                        continue
                    j = code_pos[c]
                    if not _can_sell(i, j):
                        continue
                    sell_px = float(open_[i, j]) * (1.0 - slippage)
                    qty = shares.pop(c)
                    gross = qty * sell_px
                    fee = max(gross * commission, min_commission) + gross * stamp
                    cash += gross - fee
                    basis = cost_basis.pop(c, sell_px)
                    realized_pnls.append((sell_px - basis) * qty - fee)
                    turnover_sum += gross
                    _record_trade(day_str, c, "SELL", sell_px, qty, fee, "rebalance")
                # 2) 超配持仓减仓回目标权重（目标仓位为 0 时清空；未卖出成功的非目标持仓占用敞度预算）
                est_equity = cash + sum(shares[c] * _open_val(i, code_pos[c]) for c in shares)
                non_target_val = sum(
                    shares[c] * _open_val(i, code_pos[c]) for c in shares if c not in tset
                )
                invest_budget = max(exposure * est_equity - non_target_val, 0.0)
                # 以完整篮子 top_n 为分母：行业上限导致目标数不足时不把剩余预算重新归一化，保留现金
                per_name = invest_budget / max(top_n, n_target) if n_target else 0.0
                for c in targets:
                    if c not in shares:
                        continue
                    j = code_pos[c]
                    if not _can_sell(i, j):
                        continue
                    cur_val = shares[c] * float(open_[i, j])
                    if per_name > 0 and cur_val <= per_name * 1.02:
                        continue
                    sell_px = float(open_[i, j]) * (1.0 - slippage)
                    if per_name <= 0:
                        qty = shares[c]
                    else:
                        qty = int(np.floor((cur_val - per_name) / sell_px / 100.0)) * 100
                        qty = min(qty, shares[c])
                    if qty <= 0:
                        continue
                    gross = qty * sell_px
                    fee = max(gross * commission, min_commission) + gross * stamp
                    cash += gross - fee
                    basis = cost_basis.get(c, sell_px)
                    realized_pnls.append((sell_px - basis) * qty - fee)
                    shares[c] -= qty
                    if shares[c] <= 0:
                        shares.pop(c)
                        cost_basis.pop(c, None)
                    turnover_sum += gross
                    _record_trade(day_str, c, "SELL", sell_px, qty, fee, "rebalance_trim")
                # 3) 买入低配目标（同样扣除未卖出成功的非目标持仓占用）
                est_equity = cash + sum(shares[c] * _open_val(i, code_pos[c]) for c in shares)
                non_target_val = sum(
                    shares[c] * _open_val(i, code_pos[c]) for c in shares if c not in tset
                )
                invest_budget = max(exposure * est_equity - non_target_val, 0.0)
                per_name = invest_budget / max(top_n, n_target) if n_target else 0.0
                for c in targets:
                    j = code_pos[c]
                    if not _can_buy(i, j):
                        continue
                    cur_val = shares.get(c, 0.0) * float(open_[i, j])
                    delta = per_name - cur_val
                    if delta <= 0:
                        continue
                    buy_px = float(open_[i, j]) * (1.0 + slippage)
                    budget = min(delta, cash)
                    qty = int(np.floor(budget / (buy_px * (1.0 + commission)) / 100.0)) * 100
                    if qty <= 0:
                        continue
                    gross = qty * buy_px
                    fee = max(gross * commission, min_commission)
                    if gross + fee > cash:
                        continue
                    cash -= gross + fee
                    old_qty = shares.get(c, 0.0)
                    old_basis = cost_basis.get(c, 0.0)
                    shares[c] = old_qty + qty
                    cost_basis[c] = (old_basis * old_qty + gross + fee) / shares[c]
                    turnover_sum += gross
                    _record_trade(day_str, c, "BUY", buy_px, qty, fee, "rebalance")

        hp = np.where(np.isfinite(close[i]), close[i], last_price)
        last_price = hp

        for c in list(shares.keys()):
            j = code_pos[c]
            if delist_idx[j] <= i:
                px = float(last_price[j]) if np.isfinite(last_price[j]) else 0.0
                qty = shares.pop(c)
                sell_px = px * (1.0 - slippage) if px > 0 else 0.0
                gross = qty * sell_px
                fee = (max(gross * commission, min_commission) + gross * stamp) if gross > 0 else 0.0
                cash += max(gross - fee, 0.0)
                basis = cost_basis.pop(c, sell_px)
                realized_pnls.append((sell_px - basis) * qty - fee)
                _record_trade(dates[i].strftime("%Y-%m-%d"), c, "SELL", sell_px, qty, fee, "delist_settlement")
                turnover_sum += gross

        eq = cash + sum(shares.get(c, 0) * last_price[code_pos[c]] for c in shares)
        equity_curve[i] = eq
        equity_hist.append(eq)

        # 收盘后（只使用 ≤ i 日数据）生成下一交易日执行的调仓目标
        if (i - i_warmup_end) % rebal == 0 and i < i_end:
            targets, exposure = _select_targets(i)
            pending = (targets, exposure)
            _, vs = _exposure_at(i)
            exposure_log.append({
                "date": dates[i].strftime("%Y-%m-%d"),
                "exposure": exposure,
                "trend_exposure": float(trend_exp[i]) if tf.get("enabled", False) else 1.0,
                "vol_scale": vs,
                "n_targets": len(targets),
            })

    bt_idx = dates[i_warmup_end:i_end + 1]
    equity = pd.Series(equity_curve[i_warmup_end:i_end + 1], index=bt_idx, name="equity").fillna(capital)
    daily_ret = equity.pct_change().fillna(0.0)
    metrics = _perf_metrics(equity, daily_ret)
    avg_equity = float(equity.mean()) if len(equity) else capital
    metrics["annualized_turnover"] = float(turnover_sum / max(avg_equity, 1.0) / max(len(equity) / 252.0, 1e-6))
    metrics["n_trades"] = len(trades)
    metrics["trade_win_rate"] = float(np.mean(np.array(realized_pnls) > 0)) if realized_pnls else np.nan
    exp_df = pd.DataFrame(exposure_log)
    if len(exp_df):
        metrics["avg_exposure"] = float(exp_df["exposure"].mean())
        metrics["avg_exposure"] = float(exp_df["exposure"].mean())
    else:
        metrics["avg_exposure"] = 1.0

    # 基准指标
    bench_metrics: dict[str, dict[str, Any]] = {}
    for sym, bdf in (getattr(dataset, "indices", {}) or {}).items():
        if bdf is None or not len(bdf):
            continue
        bdf = bdf.copy()
        bdf["date"] = pd.to_datetime(bdf["date"])
        b = bdf.set_index("date")["close"].reindex(bt_idx.union(pd.to_datetime(bdf["date"]))).sort_index().ffill()
        b = b.reindex(bt_idx).bfill()
        if b.notna().sum() < 2:
            continue
        b_ret = b.pct_change().fillna(0.0)
        bm = _perf_metrics(b / b.iloc[0] * capital, b_ret)
        ex_daily = daily_ret - b_ret
        te = ex_daily.std(ddof=1) * np.sqrt(252.0)
        bm["excess_annualized_return"] = float(metrics["annualized_return"] - bm["annualized_return"])
        bm["information_ratio"] = float(ex_daily.mean() * 252.0 / te) if te > 0 else np.nan
        bench_metrics[sym] = bm

    trades_df = pd.DataFrame(trades)
    last_i = i_end
    latest_candidates = top_candidates(score, eligible, dates[last_i], top_n=top_n)
    holdings_rows = []
    for c, qty in shares.items():
        j = code_pos[c]
        px = last_price[j]
        holdings_rows.append({"code": c, "shares": qty,
                              "last_price": round(float(px), 3) if np.isfinite(px) else np.nan,
                              "value": round(float(qty * px), 2) if np.isfinite(px) else np.nan})
    holdings_df = pd.DataFrame(holdings_rows)

    yearly = equity.resample("YE").last().pct_change()
    if len(yearly):
        yearly.iloc[0] = equity.resample("YE").last().iloc[0] / capital - 1.0
    yearly_df = yearly.to_frame("return")
    yearly_df.index = yearly_df.index.year

    params = {
        "start_date": bt_idx[0].strftime("%Y-%m-%d"),
        "end_date": bt_idx[-1].strftime("%Y-%m-%d"),
        "warmup_start": dates[i0].strftime("%Y-%m-%d"),
        "warmup_end": dates[max(i_warmup_end - 1, 0)].strftime("%Y-%m-%d"),
        "top_n": top_n,
        "rebalance_days": rebal,
        "buffer_ratio": buffer_ratio,
        "commission": commission,
        "stamp_tax": stamp,
        "slippage": slippage,
        "initial_capital": capital,
        "trend_filter": tf,
        "vol_target": vt,
        "min_exposure": min_exposure,
        "max_exposure": max_exposure,
        "execution": "T 日收盘算信号，T+1 开盘成交；目标权重 = exposure / top_n",
        "avg_exposure": metrics["avg_exposure"],
    }
    res = BacktestResult(
        equity=equity,
        daily_returns=daily_ret,
        metrics=metrics,
        benchmark_metrics=bench_metrics,
        trades=trades_df,
        holdings=holdings_df,
        yearly=yearly_df,
        top_latest=latest_candidates,
        params=params,
    )
    res.exposures = exp_df  # type: ignore[attr-defined]
    return res
