"""T+1 调仓回测引擎。

时点与交易约束：
  - 信号在 T 日收盘后计算（只用 ≤T 数据），在 T+1 开盘成交。
  - 股票池：非 ST（快照黑名单口径）、上市满 N 日、T 日正常交易、20 日均成交额达标、价格达标。
  - 涨停开盘/一字板不买入；跌停开盘不卖出（顺延到下一个调仓日再尝试）。
  - 停牌（当日无 bar）不可买入/卖出。
  - 成本：买卖双边佣金、卖出印花税、双边滑点；按 100 股整数手交易。
  - 回测区间起于 backtest.start_date，之前的 warmup 期只用于因子滚动/标准化，不计入净值。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.model.composite import top_candidates
from ashare_quant.utils import normalize_code


def limit_thresholds(codes: pd.Index, st_codes: set | None = None) -> pd.Series:
    """板块涨跌停阈值：主板 10%（ST 5%）、创业板/科创板 20%（ST 仍为 20%）、北交所 30%。"""
    out = []
    st_codes = st_codes or set()
    for c in codes:
        c = str(c)
        if c.startswith(("300", "301", "688", "689")):
            out.append(20.0)
        elif c.startswith(("4", "8")) or c.startswith("92"):
            out.append(30.0)
        elif c in st_codes:
            out.append(5.0)
        else:
            out.append(10.0)
    return pd.Series(out, index=codes, dtype="float64")


@dataclass
class BacktestResult:
    equity: pd.Series
    daily_returns: pd.Series
    metrics: dict[str, Any]
    benchmark_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    trades: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    holdings: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    yearly: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    top_latest: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    params: dict[str, Any] = field(default_factory=dict)


def _perf_metrics(equity: pd.Series, daily_ret: pd.Series) -> dict[str, Any]:
    equity = equity.dropna()
    if len(equity) < 2:
        return {}
    n = len(equity) - 1
    total = equity.iloc[-1] / equity.iloc[0] - 1.0
    ann = (1.0 + total) ** (252.0 / max(n, 1)) - 1.0
    vol = daily_ret.std(ddof=1) * np.sqrt(252.0)
    sharpe = (daily_ret.mean() * 252.0 / vol) if vol > 0 else np.nan
    cummax = equity.cummax()
    dd = equity / cummax - 1.0
    mdd = float(dd.min())
    calmar = ann / abs(mdd) if mdd < 0 else np.nan
    win = float((daily_ret > 0).mean())
    return {
        "total_return": float(total),
        "annualized_return": float(ann),
        "annualized_volatility": float(vol),
        "sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "max_drawdown": mdd,
        "calmar": float(calmar) if np.isfinite(calmar) else np.nan,
        "daily_win_rate": win,
        "n_days": int(len(equity)),
    }


def _benchmark(bench_close: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    b = bench_close.reindex(dates).ffill()
    return b


def run_backtest(
    composite: pd.DataFrame,
    eligible: pd.DataFrame,
    panels: dict[str, pd.DataFrame],
    dataset,
    cfg: dict[str, Any],
) -> BacktestResult:
    bt = cfg["backtest"]
    dates = pd.DatetimeIndex(panels["close"].index)
    codes = panels["close"].columns
    open_ = panels["open"].astype("float64").values
    close = panels["close"].ffill().astype("float64").values
    volume = panels["volume"].astype("float64").values
    prev_close = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    comp = composite.reindex(index=dates, columns=codes).astype("float64").values
    elig = eligible.reindex(index=dates, columns=codes).fillna(False).astype(bool).values
    base_lim = limit_thresholds(codes).values
    lim = np.tile(base_lim, (len(dates), 1))
    st_daily = getattr(dataset, "st_daily", None)
    if st_daily is not None and len(st_daily):
        # 涨跌停阈值按当日 ST 状态：仅主板 ST 取 5%；创业板/科创板 ST 仍为 20%，北交所 30%
        stm = st_daily.reindex(index=dates, columns=codes).fillna(False).astype(bool).values
        lim[stm & (lim == 10.0)] = 5.0

    bt_start = pd.Timestamp(bt["start_date"])
    bt_end = pd.Timestamp(bt["end_date"])
    warmup_start = pd.Timestamp(bt.get("warmup_start", bt_start))
    i0 = int(np.searchsorted(dates.values, np.datetime64(warmup_start), side="left"))
    i_warmup_end = int(np.searchsorted(dates.values, np.datetime64(bt_start), side="left"))
    i_end = int(np.searchsorted(dates.values, np.datetime64(bt_end), side="right")) - 1
    i0 = min(i0, i_warmup_end)
    if i_end <= i_warmup_end:
        raise ValueError("回测区间没有有效交易日")

    top_n = int(bt.get("top_n", 30))
    rebal = int(bt.get("rebalance_days", 5))
    commission = float(bt.get("commission", 0.00025))
    stamp = float(bt.get("stamp_tax", 0.0005))
    slippage = float(bt.get("slippage", 0.001))
    buffer = float(bt.get("limit_buffer", 0.005))
    capital = float(bt.get("initial_capital", 1_000_000.0))

    signal_days: dict[int, list[str]] = {}
    day = i_warmup_end  # 第一个回测交易日作为首个信号日
    while day < i_end:
        sc = comp[day].copy()
        mask = elig[day] & np.isfinite(sc)
        if mask.sum() >= top_n:
            idx = np.where(mask)[0]
            order = idx[np.argsort(-sc[idx])]
            signal_days[day + 1] = [codes[j] for j in order[:top_n]]  # 次日执行
        day += rebal

    code_pos = {c: i for i, c in enumerate(codes)}
    # 退市结算日：stock_basic.outDate（首个 >= outDate 的交易日），未退市记为 n_days+1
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
        """开盘时点估值：优先用当日开盘价，停牌沿用上一交易日收盘（不含当日收盘）。"""
        px = open_[i, j]
        return float(px) if np.isfinite(px) else float(last_price[j])

    def _record_trade(day_str: str, c: str, side: str, price: float, qty: float, fee: float, reason: str) -> None:
        gross = qty * price
        trades.append({"date": day_str, "code": c, "side": side, "price": round(price, 3),
                       "shares": qty, "amount": round(gross, 2), "fee": round(fee, 2), "reason": reason})

    for i in range(i_warmup_end, i_end + 1):
        if i in signal_days:
            targets = signal_days[i]
            tset = set(targets)
            n_target = len(targets)
            day_str = dates[i].strftime("%Y-%m-%d")

            # 1) 卖出不在目标中的全部持仓（开盘价，跌停/停牌不可卖）
            for c in list(shares.keys()):
                if c in tset:
                    continue
                j = code_pos[c]
                if not _can_sell(i, j):
                    continue
                sell_px = float(open_[i, j]) * (1.0 - slippage)
                qty = shares.pop(c)
                gross = qty * sell_px
                fee = max(gross * commission, 5.0) + gross * stamp
                cash += gross - fee
                basis = cost_basis.pop(c, sell_px)
                realized_pnls.append((sell_px - basis) * qty - fee)
                turnover_sum += gross
                _record_trade(day_str, c, "SELL", sell_px, qty, fee, "rebalance")

            # 2) 对仍保留在目标中的超配持仓做减仓，使权重回到等权
            est_equity = cash + sum(shares[c] * _open_val(i, code_pos[c]) for c in shares)
            per_name = est_equity / n_target if n_target else 0.0
            for c in targets:
                if c not in shares or per_name <= 0:
                    continue
                j = code_pos[c]
                if not _can_sell(i, j):
                    continue
                cur_val = shares[c] * float(open_[i, j])
                if cur_val <= per_name * 1.02:
                    continue
                sell_px = float(open_[i, j]) * (1.0 - slippage)
                qty = int(np.floor((cur_val - per_name) / sell_px / 100.0)) * 100
                qty = min(qty, shares[c])
                if qty <= 0:
                    continue
                gross = qty * sell_px
                fee = max(gross * commission, 5.0) + gross * stamp
                cash += gross - fee
                basis = cost_basis.get(c, sell_px)
                realized_pnls.append((sell_px - basis) * qty - fee)
                shares[c] -= qty
                if shares[c] <= 0:
                    shares.pop(c)
                    cost_basis.pop(c, None)
                turnover_sum += gross
                _record_trade(day_str, c, "SELL", sell_px, qty, fee, "rebalance_trim")

            # 3) 用开盘价重估净值，等权买入低配目标
            est_equity = cash + sum(shares[c] * _open_val(i, code_pos[c]) for c in shares)
            per_name = est_equity / n_target if n_target else 0.0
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
                fee = max(gross * commission, 5.0)
                if gross + fee > cash:
                    continue
                cash -= gross + fee
                old_qty = shares.get(c, 0.0)
                old_basis = cost_basis.get(c, 0.0)
                shares[c] = old_qty + qty
                # 成本价包含买入佣金，逐笔胜负按净盈亏统计
                cost_basis[c] = (old_basis * old_qty + gross + fee) / shares[c]
                turnover_sum += gross
                _record_trade(day_str, c, "BUY", buy_px, qty, fee, "rebalance")

        # 收盘盯市（停牌沿用上一交易日收盘）
        last_price = np.where(np.isfinite(close[i]), close[i], last_price)

        # 退市结算：持仓股到达退市日时按最后可得价格强制了结（扣卖出费用），不再无限期挂账
        for c in list(shares.keys()):
            j = code_pos[c]
            if delist_idx[j] <= i:
                px = float(last_price[j]) if np.isfinite(last_price[j]) else 0.0
                qty = shares.pop(c)
                sell_px = px * (1.0 - slippage) if px > 0 else 0.0
                gross = qty * sell_px
                fee = (max(gross * commission, 5.0) + gross * stamp) if gross > 0 else 0.0
                cash += max(gross - fee, 0.0)
                basis = cost_basis.pop(c, sell_px)
                realized_pnls.append((sell_px - basis) * qty - fee)
                _record_trade(dates[i].strftime("%Y-%m-%d"), c, "SELL", sell_px, qty, fee, "delist_settlement")
                turnover_sum += gross

        equity_curve[i] = cash + sum(shares.get(c, 0) * last_price[code_pos[c]] for c in shares)

    bt_idx = dates[i_warmup_end:i_end + 1]
    equity = pd.Series(equity_curve[i_warmup_end:i_end + 1], index=bt_idx, name="equity")
    equity = equity.fillna(capital)
    daily_ret = equity.pct_change().fillna(0.0)
    metrics = _perf_metrics(equity, daily_ret)
    avg_equity = float(equity.mean()) if len(equity) else capital
    metrics["annualized_turnover"] = float(turnover_sum / max(avg_equity, 1.0) / max(len(equity) / 252.0, 1e-6))
    metrics["n_trades"] = len(trades)
    if realized_pnls:
        metrics["trade_win_rate"] = float(np.mean(np.array(realized_pnls) > 0))
    else:
        metrics["trade_win_rate"] = np.nan

    bench_metrics: dict[str, dict[str, Any]] = {}
    for sym, bdf in (getattr(dataset, "indices", {}) or {}).items():
        if bdf is None or not len(bdf):
            continue
        bdf = bdf.copy()
        bdf["date"] = pd.to_datetime(bdf["date"])
        b = _benchmark(bdf.set_index("date")["close"], bt_idx)
        if b.notna().sum() < 2:
            continue
        b = b.ffill().bfill()
        b_ret = b.pct_change().fillna(0.0)
        bm = _perf_metrics(b / b.iloc[0] * capital, b_ret)
        # 超额指标
        excess_ann = metrics["annualized_return"] - bm["annualized_return"]
        ex_daily = daily_ret - b_ret
        te = ex_daily.std(ddof=1) * np.sqrt(252.0)
        bm["excess_annualized_return"] = float(excess_ann)
        bm["information_ratio"] = float(ex_daily.mean() * 252.0 / te) if te > 0 else np.nan
        bench_metrics[sym] = bm

    trades_df = pd.DataFrame(trades)
    last_i = i_end
    latest_score = composite.loc[dates[last_i]]
    el_last = eligible.loc[dates[last_i]]
    latest_candidates = top_candidates(composite, eligible, dates[last_i], top_n=top_n)

    holdings_rows = []
    for c, qty in shares.items():
        j = code_pos[c]
        px = last_price[j]
        holdings_rows.append({"code": c, "shares": qty, "last_price": round(float(px), 3) if np.isfinite(px) else np.nan,
                              "value": round(float(qty * px), 2) if np.isfinite(px) else np.nan})
    holdings_df = pd.DataFrame(holdings_rows)

    yearly = equity.resample("YE").last().pct_change()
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
        "commission": commission,
        "stamp_tax": stamp,
        "slippage": slippage,
        "initial_capital": capital,
        "execution": "T 日收盘算信号，T+1 开盘成交",
        "price_adjust": cfg["data"].get("adjust", "qfq"),
        "n_days": len(bt_idx),
        "n_signals": len(signal_days),
        "universe_size_mean": float(elig[i_warmup_end:i_end + 1].sum(axis=1).mean()),
        "latest_signal_date": dates[last_i].strftime("%Y-%m-%d"),
        "weights": cfg["factors"]["weights"],
    }
    return BacktestResult(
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


def latest_signal_date(panels: dict[str, pd.DataFrame], cfg: dict[str, Any]) -> pd.Timestamp:
    dates = pd.DatetimeIndex(panels["close"].index)
    bt_end = pd.Timestamp(cfg["backtest"]["end_date"])
    i_end = int(np.searchsorted(dates.values, np.datetime64(bt_end), side="right")) - 1
    return dates[i_end]
