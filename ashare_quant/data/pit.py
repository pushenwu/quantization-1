"""Point-in-time 股票池与 ST 状态数据。

- 股票基础信息（含已退市股票及其退市日期）来自 baostock `query_stock_basic`。
- 每日 ST 状态来自 baostock `query_history_k_data_plus(..., isST)`，按股票缓存到
  `data/cache/st/{code}.parquet`，断点续传。
- 所有缓存都记录请求区间（sidecar meta），区间不覆盖时重新拉取。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from ashare_quant.utils import normalize_code

logger = logging.getLogger("ashare_quant.pit")


def _bs_login():
    import baostock as bs

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed: {lg.error_msg}")
    return bs


def _to_bs_code(code: str) -> str:
    c = normalize_code(code)
    if c.startswith(("6", "9")):
        return f"sh.{c}"
    if c.startswith(("4", "8")) or c.startswith("92"):
        return f"bj.{c}"
    return f"sz.{c}"


def fetch_stock_basic(cache_dir: Path, refresh: bool = False) -> pd.DataFrame:
    path = cache_dir / "meta" / "stock_basic.parquet"
    if not refresh and path.exists():
        df = pd.read_parquet(path)
        if len(df):
            df["code"] = df["code"].map(normalize_code)
            df["outDate"] = df["outDate"].fillna("").astype(str)
            df["ipoDate"] = df["ipoDate"].fillna("").astype(str)
            return df
    bs = _bs_login()
    try:
        rs = bs.query_stock_basic()
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        df = pd.DataFrame(rows, columns=rs.fields)
    finally:
        bs.logout()
    df["code"] = df["code"].map(normalize_code)
    df["outDate"] = df["outDate"].fillna("")
    df["ipoDate"] = df["ipoDate"].fillna("")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def a_share_codes_in_period(basic: pd.DataFrame, start: str, end: str, exclude_bj: bool = True) -> list[str]:
    """在 [start, end] 区间内曾上市交易过的全部 A 股（含期间退市、含 ST）。"""
    df = basic[basic["type"] == "1"].copy()
    df = df[df["ipoDate"] <= end]
    df = df[(df["outDate"] == "") | (df["outDate"] >= start)]
    codes = df["code"].map(normalize_code).tolist()
    if exclude_bj:
        codes = [c for c in codes if not (c.startswith(("4", "8")) or c.startswith("92"))]
    return sorted(set(codes))


def fetch_st_history(
    cache_dir: Path, codes: list[str], start: str, end: str, refresh: bool = False
) -> pd.DataFrame:
    """按股票拉取每日 isST 状态并缓存；返回长表 (date, code, is_st)。"""
    st_dir = cache_dir / "st"
    st_dir.mkdir(parents=True, exist_ok=True)
    coverage = f"{start}_{end}"
    frames: list[pd.DataFrame] = []
    todo: list[str] = []
    for code in codes:
        p = st_dir / f"{code}.parquet"
        m = st_dir / f"{code}.meta.json"
        ok = False
        if not refresh and p.exists() and m.exists():
            try:
                ok = json.loads(m.read_text(encoding="utf-8")).get("range") == coverage
            except Exception:  # noqa: BLE001
                ok = False
        if ok:
            try:
                frames.append(pd.read_parquet(p))
            except Exception:  # noqa: BLE001
                todo.append(code)
        else:
            todo.append(code)
    if todo:
        logger.info("拉取每日 ST 状态: 待拉 %d 只，缓存命中 %d 只", len(todo), len(frames))
        bs = _bs_login()
        try:
            for k, code in enumerate(todo):
                try:
                    rs = bs.query_history_k_data_plus(
                        _to_bs_code(code),
                        "date,isST,tradestatus",
                        start_date=start,
                        end_date=end,
                        frequency="d",
                        adjustflag="3",
                    )
                    rows = []
                    while rs.error_code == "0" and rs.next():
                        rows.append(rs.get_row_data())
                    df = pd.DataFrame(rows, columns=rs.fields)
                    if len(df):
                        out = pd.DataFrame({
                            "date": df["date"].astype(str),
                            "code": code,
                            "is_st": df["isST"].astype(int).astype(bool),
                            "tradestatus": pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0).astype(int),
                        })
                    else:
                        out = pd.DataFrame(columns=["date", "code", "is_st", "tradestatus"])
                    p = st_dir / f"{code}.parquet"
                    out.to_parquet(p, index=False)
                    (st_dir / f"{code}.meta.json").write_text(
                        json.dumps({"range": coverage}, ensure_ascii=False), encoding="utf-8"
                    )
                    frames.append(out)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("ST 状态拉取 %s 失败: %s", code, exc)
                if (k + 1) % 200 == 0:
                    logger.info("ST 状态进度 %d/%d", k + 1, len(todo))
        finally:
            bs.logout()
    if not frames:
        return pd.DataFrame(columns=["date", "code", "is_st", "tradestatus"])
    return pd.concat(frames, ignore_index=True)


def st_mask_from_long(st_long: pd.DataFrame, dates: pd.DatetimeIndex, codes: list[str]) -> pd.DataFrame:
    """把长表 ST 状态转成 date × code 的布尔面板（无记录的日期视为非 ST）。"""
    if st_long is None or not len(st_long):
        return pd.DataFrame(False, index=dates, columns=codes)
    s = st_long.copy()
    s["date"] = pd.to_datetime(s["date"])
    s["is_st"] = s["is_st"].astype(bool)
    mask = s.pivot_table(index="date", columns="code", values="is_st", aggfunc="last")
    mask = mask.reindex(index=dates, columns=codes).fillna(False).astype(bool)
    return mask
