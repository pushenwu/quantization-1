"""数据集装配：把行情、指数、行业、板块、事件拼成统一 Dataset。"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ashare_quant.data.cache import BAR_COLUMNS, EVENT_COLUMNS, AkshareSource, _read_table, _write_table
from ashare_quant.data.events import EventFetcher

logger = logging.getLogger("ashare_quant.pipeline")


@dataclass
class Dataset:
    bars: pd.DataFrame
    calendar: pd.DatetimeIndex
    stock_list: pd.DataFrame
    industry_map: pd.DataFrame
    indices: dict[str, pd.DataFrame] = field(default_factory=dict)
    events: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=EVENT_COLUMNS))
    ths_industry: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    ths_concept: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    st_codes: set = field(default_factory=set)
    meta: dict[str, Any] = field(default_factory=dict)


def _st_codes_from_names(stock_list: pd.DataFrame) -> set:
    names = stock_list["name"].astype(str)
    mask = names.str.contains("ST", case=False, na=False) | names.str.contains("退", na=False)
    return set(stock_list.loc[mask, "code"].astype(str))


def build_dataset(cfg: dict[str, Any], refresh: bool = False) -> Dataset:
    dc = cfg["data"]
    start, end, adjust = dc["start_date"], dc["end_date"], dc.get("adjust", "qfq")
    if dc.get("source", "akshare") == "synthetic":
        from ashare_quant.synth import make_synthetic_dataset

        return make_synthetic_dataset(cfg)

    src = AkshareSource(cfg)
    stock_list = src.stock_list(refresh=refresh)
    calendar = src.trade_calendar(refresh=refresh)
    calendar = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))]

    prep_dir = Path(dc["cache_dir"]) / "prepared"
    prep_path = prep_dir / f"bars_{start}_{end}_{adjust}.parquet"
    bars = None if refresh else _read_table(prep_path)
    failures: list[dict] = []
    if bars is None or not len(bars):
        codes = stock_list["code"].astype(str).tolist()
        st = _st_codes_from_names(stock_list)
        u = dc.get("universe", {})
        if u.get("exclude_bj", True):
            codes = [c for c in codes if not (c.startswith(("4", "8")) or c.startswith("92"))]
        if u.get("exclude_st", True):
            codes = [c for c in codes if c not in st]
        logger.info("拉取全市场日线: %d 只 (%s ~ %s, adjust=%s)", len(codes), start, end, adjust)
        bars, failures = src.fetch_all_bars(codes, start, end, adjust=adjust, force=refresh)
        if len(bars):
            _write_table(bars, prep_path)
    if len(bars):
        bars["date"] = bars["date"].astype(str)
        bars["code"] = bars["code"].astype(str).str.zfill(6)

    indices: dict[str, pd.DataFrame] = {}
    for sym in [dc.get("benchmark", "sh000300"), dc.get("benchmark2", "sh000905"), "sh000852"]:
        try:
            df = src.index_daily(sym, refresh=refresh)
            df["date"] = df["date"].astype(str)
            indices[sym] = df
        except Exception as exc:  # noqa: BLE001
            logger.warning("指数 %s 拉取失败: %s", sym, exc)

    try:
        industry_map = src.industry_map(refresh=refresh)
    except Exception as exc:  # noqa: BLE001
        logger.warning("行业映射失败: %s，使用未分类兜底", exc)
        industry_map = pd.DataFrame({"code": stock_list["code"], "industry": "未分类"})

    events = EventFetcher(src, start, end).fetch_all(
        force=refresh, include_management_change=bool(dc.get("include_management_change", False))
    )

    # THS 板块指数接口对长区间不稳定（分页/历史深度受限），只取近一年用于板块动量快照
    ths_start = (pd.Timestamp(end) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    ths_ind = pd.DataFrame()
    if dc.get("ths_industry", True):
        try:
            ths_ind = src.ths_industry_indices(ths_start, end, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            logger.warning("THS 行业指数失败: %s", exc)
    ths_con = pd.DataFrame()
    if dc.get("ths_concepts"):
        try:
            ths_con = src.ths_concept_indices(dc["ths_concepts"], ths_start, end, refresh=refresh)
        except Exception as exc:  # noqa: BLE001
            logger.warning("THS 概念指数失败: %s", exc)

    meta = {
        "source": "akshare",
        "adjust": adjust,
        "start": start,
        "end": end,
        "n_stocks_fetched": int(bars["code"].nunique()) if len(bars) else 0,
        "n_failures": len(failures),
        "failures": failures[:50],
        "events_rows": int(len(events)),
        "industry_rows": int(len(industry_map)),
    }
    return Dataset(
        bars=bars,
        calendar=calendar,
        stock_list=stock_list,
        industry_map=industry_map,
        indices=indices,
        events=events,
        ths_industry=ths_ind,
        ths_concept=ths_con,
        st_codes=_st_codes_from_names(stock_list),
        meta=meta,
    )
