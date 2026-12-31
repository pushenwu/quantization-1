"""离线合成数据生成器（用于单元测试与无网络 CI smoke test）。

显式嵌入若干可被因子捕捉的结构：
  - 低波动溢价（低波动股票未来收益更高）
  - 短期动量/涨速延续
  - 行业动量
  - 事件冲击（公告后按半衰期衰减的正向漂移）
因此合成数据上因子 IC 应显著非零，可用于验证整条链路。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.data.cache import EVENT_COLUMNS
from ashare_quant.data.pipeline import Dataset


def make_synthetic_dataset(cfg: dict[str, Any]) -> Dataset:
    dc = cfg["data"]
    seed = int(dc.get("synthetic_seed", 42))
    rng = np.random.default_rng(seed)
    n_stocks = int(dc.get("synthetic_n_stocks", 120))
    n_days = int(dc.get("synthetic_n_days", 620))
    end = pd.Timestamp(dc.get("end_date", "2026-12-26"))
    cal = pd.bdate_range(end=end, periods=n_days)
    start = cal[0].strftime("%Y-%m-%d")
    end_s = cal[-1].strftime("%Y-%m-%d")

    codes = [f"{600000 + i:06d}" if i % 2 == 0 else f"{i:06d}" for i in range(n_stocks)]
    industries = ["半导体", "银行", "医药", "汽车", "计算机", "新能源"]
    ind_of = rng.choice(industries, size=n_stocks)
    ind_idx = np.array([industries.index(x) for x in ind_of])

    # 个股特征（静态）
    base_vol = np.clip(rng.lognormal(mean=np.log(0.018), sigma=0.3, size=n_stocks), 0.008, 0.05)
    base_price = rng.uniform(5, 60, size=n_stocks)
    shares = rng.uniform(1e8, 5e9, size=n_stocks)
    # 行业日收益（含动量）
    ind_mom = rng.normal(0.0002, 0.0004, size=len(industries))
    ind_ret = np.zeros((n_days, len(industries)))
    for t in range(n_days):
        ind_ret[t] = ind_mom * (1 + 0.02 * t) / 10 + rng.normal(0, 0.008, size=len(industries))

    mkt_ret = rng.normal(0.0002, 0.01, size=n_days)

    # 事件：每只股票在随机日期发布一次利好/利空事件
    event_rows = []
    event_effect = np.zeros((n_days, n_stocks))
    for i in range(n_stocks):
        n_ev = rng.integers(0, 4)
        for _ in range(n_ev):
            t_ev = int(rng.integers(30, n_days - 20))
            direction = 1.0 if rng.random() < 0.6 else -1.0
            strength = float(rng.uniform(0.4, 1.0))
            category = str(rng.choice(["earnings_forecast", "repurchase", "lhb", "dividend", "restricted_release"]))
            event_rows.append(
                {
                    "date": cal[t_ev].strftime("%Y-%m-%d"),
                    "code": codes[i],
                    "category": category,
                    "sub_type": category,
                    "direction": direction,
                    "strength": strength,
                    "source": "synthetic",
                }
            )
            # 事件后 10 日漂移
            horizon = 10
            for k in range(horizon + 1):
                if t_ev + k < n_days:
                    event_effect[t_ev + k, i] += direction * strength * 0.004 * (0.85 ** k)

    # 收益生成：市场 + 行业 + 低波动溢价 + 短期反转/动量 + 事件 + 特质波动
    rets = np.zeros((n_days, n_stocks))
    for t in range(1, n_days):
        prev5 = rets[max(0, t - 5):t].sum(axis=0) if t >= 5 else np.zeros(n_stocks)
        alpha = (
            0.012 * (0.018 - base_vol)  # 低波动溢价
            + 0.03 * prev5  # 短期动量
            + event_effect[t]
        )
        idio = rng.normal(0, 1, size=n_stocks) * base_vol
        rets[t] = mkt_ret[t] + ind_ret[t, ind_idx] + alpha + idio

    close = base_price[None, :] * np.cumprod(1 + rets, axis=0)
    high = close * (1 + np.abs(rng.normal(0, 0.01, size=close.shape)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, size=close.shape)))
    open_ = close * (1 + rng.normal(0, 0.005, size=close.shape))
    # 成交量单位：手（100 股），和交易所日线口径一致
    volume = rng.lognormal(mean=12, sigma=0.5, size=close.shape)

    rows = []
    for i, code in enumerate(codes):
        df = pd.DataFrame(
            {
                "date": cal.strftime("%Y-%m-%d"),
                "code": code,
                "open": open_[:, i],
                "high": high[:, i],
                "low": low[:, i],
                "close": close[:, i],
                "volume": volume[:, i],
                "amount": volume[:, i] * 100.0 * close[:, i],
                "amplitude": (high[:, i] - low[:, i]) / close[:, i] * 100,
                "pct_chg": rets[:, i] * 100,
                "turnover": volume[:, i] / shares[i] * 100,
            }
        )
        rows.append(df)
    bars = pd.concat(rows, ignore_index=True)

    idx_rows = []
    for sym, base, beta in [("sh000300", 3800.0, 1.0), ("sh000905", 5800.0, 1.1), ("sh000852", 6200.0, 1.2)]:
        c = base * np.cumprod(1 + (mkt_ret * beta + rng.normal(0, 0.001, n_days)))
        idx_rows.append(
            pd.DataFrame(
                {"date": cal.strftime("%Y-%m-%d"), "open": c, "high": c * 1.005, "low": c * 0.995,
                 "close": c, "volume": 1e9}
            ).assign(symbol=sym)
        )
    indices = {r["symbol"].iloc[0]: r.drop(columns=["symbol"]) for r in idx_rows}

    stock_list = pd.DataFrame({"code": codes, "name": [f"股票{i:03d}" for i in range(n_stocks)]})
    industry_map = pd.DataFrame({"code": codes, "industry": ind_of})

    # 合成 THS 板块指数（按行业聚合）
    ths_frames = []
    for ind in industries:
        mask = ind_of == ind
        c = close[:, mask].mean(axis=1)
        ths_frames.append(
            pd.DataFrame({"date": cal.strftime("%Y-%m-%d"), "board": ind, "close": c,
                          "volume": volume[:, mask].sum(axis=1), "amount": (volume[:, mask] * 100.0 * close[:, mask]).sum(axis=1)})
        )
    ths_ind = pd.concat(ths_frames, ignore_index=True)

    events = pd.DataFrame(event_rows, columns=EVENT_COLUMNS)

    return Dataset(
        bars=bars,
        calendar=pd.DatetimeIndex(cal),
        stock_list=stock_list,
        industry_map=industry_map,
        indices=indices,
        events=events,
        ths_industry=ths_ind,
        ths_concept=pd.DataFrame(),
        st_codes=set(),
        meta={"source": "synthetic", "seed": seed, "start": start, "end": end_s, "n_stocks_fetched": n_stocks},
    )
