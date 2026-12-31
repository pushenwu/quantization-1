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
    st_daily: pd.DataFrame | None = None
    stock_basic: pd.DataFrame | None = None
    investigation_events: pd.DataFrame | None = None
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
    cache_dir = Path(dc["cache_dir"])
    stock_list = src.stock_list(refresh=refresh)
    calendar = src.trade_calendar(start=start, end=end, refresh=refresh)

    # --- point-in-time 股票池：区间内曾上市交易的全部 A 股（含期间退市、含 ST） ---
    u = dc.get("universe", {})
    exclude_bj = bool(u.get("exclude_bj", True))
    basic = None
    try:
        from ashare_quant.data.pit import a_share_codes_in_period, fetch_stock_basic

        from ashare_quant.utils import normalize_code

        basic = fetch_stock_basic(cache_dir, refresh=refresh)
        basic["code"] = basic["code"].map(normalize_code)
        codes_master = a_share_codes_in_period(basic, start, end, exclude_bj=exclude_bj)
    except Exception as exc:  # noqa: BLE001
        logger.warning("baostock 股票基础信息失败，退回当前股票列表: %s", exc)
        codes_master = stock_list["code"].astype(str).tolist()
        if exclude_bj:
            codes_master = [c for c in codes_master if not (c.startswith(("4", "8")) or c.startswith("92"))]

    # 名称表（含已退市股票的曾用名/最后简称）
    name_map = dict(zip(stock_list["code"].astype(str), stock_list["name"]))
    if basic is not None:
        from ashare_quant.utils import normalize_code

        b = basic[basic["type"] == "1"].copy()
        b["code"] = b["code"].map(normalize_code)
        for c, n in zip(b["code"], b["code_name"]):
            name_map.setdefault(str(c), str(n))
    stock_list = pd.DataFrame({"code": list(name_map.keys()), "name": list(name_map.values())})

    prep_dir = cache_dir / "prepared"
    import hashlib

    codes_digest = hashlib.md5(",".join(sorted(codes_master)).encode("utf-8")).hexdigest()[:8]
    sel_key = hashlib.md5(
        f"pit|bj{int(exclude_bj)}|{start}|{end}|{len(codes_master)}|{codes_digest}".encode("utf-8")
    ).hexdigest()[:12]
    prep_path = prep_dir / f"bars_{start}_{end}_{adjust}_pit_{sel_key}.parquet"
    bars = None if refresh else _read_table(prep_path)
    failures: list[dict] = []
    if bars is None or not len(bars):
        logger.info("拉取全市场日线（含退市/ST）: %d 只 (%s ~ %s, adjust=%s)", len(codes_master), start, end, adjust)
        bars, failures = src.fetch_all_bars(codes_master, start, end, adjust=adjust, force=refresh)
        if len(bars):
            _write_table(bars, prep_path)
    if len(bars):
        bars["date"] = bars["date"].astype(str)
        bars["code"] = bars["code"].astype(str).str.zfill(6)

    indices: dict[str, pd.DataFrame] = {}
    for sym in [dc.get("benchmark", "sh000300"), dc.get("benchmark2", "sh000905"), "sh000852"]:
        try:
            df = src.index_daily(sym, start=start, end=end, refresh=refresh)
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

    # --- point-in-time 每日 ST 状态 ---
    st_daily = None
    st_long = None
    panel_codes = sorted(bars["code"].unique().tolist()) if len(bars) else []
    if bool(u.get("exclude_st", True)) or True:
        try:
            from ashare_quant.data.pit import fetch_st_history, st_mask_from_long

            # 每日 isST 覆盖全部面板股票（含历史上曾 ST 后摘帽的股票），已缓存的断点复用；
            # 若关闭 st_all_codes，则只对“当前/最后简称含 ST/退”或“区间内退市”的股票拉取。
            if bool(u.get("st_all_codes", True)):
                st_candidates = list(panel_codes)
            else:
                st_candidates = set(_st_codes_from_names(stock_list))
                if basic is not None:
                    from ashare_quant.utils import normalize_code as _nc

                    b2 = basic[(basic["type"] == "1")].copy()
                    b2["code"] = b2["code"].map(_nc)
                    st_candidates |= _st_codes_from_names(b2.rename(columns={"code_name": "name"}))
                    dl = b2[(b2["outDate"] != "") & (b2["outDate"] >= start) & (b2["outDate"] <= end)]
                    st_candidates |= set(dl["code"].astype(str))
                st_candidates = [c for c in panel_codes if c in st_candidates]
            logger.info("需拉取每日 ST 状态的候选股票: %d 只", len(st_candidates))
            st_long = fetch_st_history(cache_dir, st_candidates, start, end, refresh=refresh)
            dates_idx = pd.DatetimeIndex(pd.to_datetime(calendar))
            st_daily = st_mask_from_long(st_long, dates_idx, panel_codes)
            logger.info("每日 ST 状态面板: %s，ST 股票日占比 %.3f%%",
                        st_daily.shape, 100.0 * float(st_daily.values.mean()) if st_daily.size else 0.0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("每日 ST 状态拉取失败，退回快照口径: %s", exc)
            st_daily = pd.DataFrame(
                False, index=pd.DatetimeIndex(pd.to_datetime(calendar)), columns=panel_codes
            )
            snap_st = _st_codes_from_names(stock_list) & set(panel_codes)
            if snap_st:
                st_daily.loc[:, sorted(snap_st)] = True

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

    # --- 立案调查/处罚公告（PIT 黑名单数据源），优先读本地缓存 ---
    inv_events = None
    try:
        from ashare_quant.data.investigation import fetch_investigation_events, load_investigation_events

        inv_events = load_investigation_events(cache_dir, start, end)
        if not len(inv_events) and bool(dc.get("fetch_investigation", False)):
            inv_events = fetch_investigation_events(
                cache_dir, start, end, workers=int(dc.get("workers", 8)), refresh=refresh
            )
        if inv_events is not None and len(inv_events):
            inv_events = inv_events[
                (inv_events["date"] >= pd.Timestamp(start)) & (inv_events["date"] <= pd.Timestamp(end))
            ].reset_index(drop=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("立案调查公告读取失败: %s", exc)
        inv_events = None

    st_codes = _st_codes_from_names(stock_list)
    meta = {
        "source": "akshare",
        "st_mode": "daily_isST" if st_daily is not None else "snapshot_fallback",
        "universe_mode": "pit_including_delisted_and_st" if basic is not None else "current_list_fallback",
        "n_delisted_in_period": int(
            (basic[(basic["type"] == "1") & (basic["outDate"] != "") & (basic["outDate"] >= start) & (basic["outDate"] <= end)].shape[0])
        ) if basic is not None else 0,
        "adjust": adjust,
        "start": start,
        "end": end,
        "n_stocks_fetched": int(bars["code"].nunique()) if len(bars) else 0,
        "n_failures": len(failures),
        "failures": failures[:50],
        "events_rows": int(len(events)),
        "industry_rows": int(len(industry_map)),
        "investigation_events": int(len(inv_events)) if inv_events is not None else 0,
        "st_codes_covered": int(len(st_candidates)) if st_daily is not None else 0,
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
        st_codes=st_codes,
        st_daily=st_daily,
        stock_basic=basic,
        investigation_events=inv_events,
        meta=meta,
    )
