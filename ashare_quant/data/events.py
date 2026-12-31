"""事件数据抓取与归一化（数据可得时点 = 公告日期/上榜日/解禁日）。

归一化后的统一事件表字段：
  date      : 事件在公开渠道可得的第一天（YYYY-MM-DD，PIT 口径，禁止用报告期替代）
  code      : 6 位股票代码
  category  : 事件大类（earnings_forecast / earnings_express / repurchase / lhb /
              restricted_release / dividend / management_change）
  sub_type  : 事件子类型（预增 / 扭亏 / 回购 / 解禁 ...）
  direction : +1 利好 / -1 利空
  strength  : 0~1 强度
  source    : 数据源标识
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ashare_quant.data.cache import EVENT_COLUMNS, AkshareSource, _read_table, _write_table
from ashare_quant.utils import normalize_code

logger = logging.getLogger("ashare_quant.events")


def _col(df: pd.DataFrame, *cands: str) -> str | None:
    for c in cands:
        if c in df.columns:
            return c
    for c in cands:
        for col in df.columns:
            if c in str(col):
                return col
    return None


def _quarter_ends(start: str, end: str, lookback_days: int = 450) -> list[str]:
    """报告期列表：公告可能落在 [start, end] 区间内的所有报告期（含上一年度的报告期）。

    财报预告/快报/分红预案的公告日期通常晚于报告期 1~12 个月，因此从 start 往前多取约 15 个月。
    """
    s = pd.Timestamp(start) - pd.Timedelta(days=lookback_days)
    # 包含 end 所在的当季报告期（如 2026-12-25 时需包含 20261231 的全年预告）
    e = pd.Timestamp(end) + pd.offsets.QuarterEnd(0)
    dates = pd.date_range(start=s, end=e, freq="QE")
    return [d.strftime("%Y%m%d") for d in dates]


def _quarters(start: str, end: str) -> list[tuple[str, str]]:
    """把区间切成季度窗口（第一个窗口从 start 精确开始，不跳过初始不完整季度）。"""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    cur = start_ts
    while cur <= end_ts:
        q_end = cur + pd.offsets.QuarterEnd(0)
        nxt = min(q_end, end_ts)
        out.append((cur.strftime("%Y%m%d"), nxt.strftime("%Y%m%d")))
        cur = nxt + pd.Timedelta(days=1)
    return out


def _years(start: str, end: str) -> list[tuple[str, str]]:
    out = []
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year
    for y in range(y0, y1 + 1):
        s = max(pd.Timestamp(start), pd.Timestamp(f"{y}-01-01"))
        e = min(pd.Timestamp(end), pd.Timestamp(f"{y}-12-31"))
        out.append((s.strftime("%Y%m%d"), e.strftime("%Y%m%d")))
    return out


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=EVENT_COLUMNS)


# ---------------- 各类事件归一化 ----------------
def _norm_earnings_forecast(raw: pd.DataFrame, src: str = "akshare.stock_yjyg_em") -> pd.DataFrame:
    if raw is None or raw.empty:
        return _empty()
    code_c, type_c, mag_c, date_c = (
        _col(raw, "股票代码"),
        _col(raw, "预告类型"),
        _col(raw, "业绩变动幅度"),
        _col(raw, "公告日期"),
    )
    if not (code_c and type_c and date_c):
        return _empty()
    if mag_c:
        df = raw[[code_c, type_c, mag_c, date_c]].rename(
            columns={code_c: "code", type_c: "sub_type", mag_c: "magnitude", date_c: "date"}
        ).copy()
    else:
        df = raw[[code_c, type_c, date_c]].rename(
            columns={code_c: "code", type_c: "sub_type", date_c: "date"}
        ).copy()
        df["magnitude"] = float("nan")
    df["code"] = df["code"].map(normalize_code)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["magnitude"] = pd.to_numeric(df["magnitude"], errors="coerce")
    strength_map = {"预增": 1.0, "略增": 0.35, "扭亏": 0.8, "续盈": 0.2,
                    "预减": 1.0, "略减": 0.3, "首亏": 0.85, "续亏": 0.6}
    df["direction"] = df["sub_type"].map(
        lambda s: 1.0 if s in ("预增", "略增", "扭亏", "续盈") else (-1.0 if s in ("预减", "略减", "首亏", "续亏") else np.nan)
    )
    base_strength = df["sub_type"].map(strength_map)
    mag_part = (df["magnitude"].abs() / 100.0).clip(lower=0, upper=1.0)
    df["strength"] = (0.5 * base_strength.fillna(0) + 0.5 * mag_part.fillna(0)).clip(0, 1)
    df = df.dropna(subset=["direction", "date"])
    df = df[df["direction"] != 0]
    df["category"] = "earnings_forecast"
    df["source"] = src
    return df[EVENT_COLUMNS]


def _norm_earnings_express(raw: pd.DataFrame, src: str = "akshare.stock_yjkb_em") -> pd.DataFrame:
    if raw is None or raw.empty:
        return _empty()
    code_c, date_c = _col(raw, "股票代码"), _col(raw, "公告日期")
    yoy_c = _col(raw, "净利润-同比增长", "净利润同比增长")
    if not (code_c and date_c and yoy_c):
        return _empty()
    df = raw[[code_c, date_c, yoy_c]].copy()
    df.columns = ["code", "date", "yoy"]
    df["code"] = df["code"].map(normalize_code)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["yoy"] = pd.to_numeric(df["yoy"], errors="coerce")
    df = df.dropna(subset=["date", "yoy"])
    df["direction"] = (df["yoy"] > 0).map({True: 1.0, False: -1.0})
    df["strength"] = (df["yoy"].abs() / 100.0).clip(0.1, 1.0)
    df["category"] = "earnings_express"
    df["sub_type"] = df["yoy"].map(lambda v: "快报预增" if v > 0 else "快报预减")
    df["source"] = src
    return df[EVENT_COLUMNS]


def _norm_repurchase(raw: pd.DataFrame, src: str = "akshare.stock_repurchase_em") -> pd.DataFrame:
    if raw is None or raw.empty:
        return _empty()
    code_c, date_c = _col(raw, "股票代码"), _col(raw, "最新公告日期")
    ratio_c = _col(raw, "占最新总股本比例-上限", "占总股本比例", "已回购股份占总股本比例")
    if not (code_c and date_c):
        return _empty()
    df = raw[[code_c, date_c] + ([ratio_c] if ratio_c else [])].copy()
    df.columns = ["code", "date"] + (["ratio"] if ratio_c else [])
    if "ratio" not in df.columns:
        df["ratio"] = 1.0
    df["code"] = df["code"].map(normalize_code)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["ratio"] = pd.to_numeric(df["ratio"], errors="coerce").fillna(1.0)
    df["direction"] = 1.0
    df["strength"] = (df["ratio"] / 10.0).clip(0.2, 1.0)
    df["category"] = "repurchase"
    df["sub_type"] = "回购"
    df["source"] = src
    df = df.dropna(subset=["date"])
    return df[EVENT_COLUMNS]


def _norm_lhb(raw: pd.DataFrame, src: str = "akshare.stock_lhb_detail_em") -> pd.DataFrame:
    if raw is None or raw.empty:
        return _empty()
    code_c, date_c = _col(raw, "代码"), _col(raw, "上榜日")
    net_ratio_c = _col(raw, "净买额占总成交比")
    net_c, amt_c = _col(raw, "龙虎榜净买额"), _col(raw, "龙虎榜成交额")
    if not (code_c and date_c):
        return _empty()
    df = raw[[c for c in [code_c, date_c, net_ratio_c, net_c, amt_c] if c]].copy()
    ren = {code_c: "code", date_c: "date"}
    out = pd.DataFrame({"code": df[code_c], "date": df[date_c]})
    net = pd.to_numeric(df[net_ratio_c], errors="coerce") if net_ratio_c else pd.Series(0.0, index=df.index)
    if net_ratio_c is None and net_c and amt_c:
        net = pd.to_numeric(df[net_c], errors="coerce") / pd.to_numeric(df[amt_c], errors="coerce").replace(0, float("nan")) * 100
    out["net_ratio"] = net.fillna(0.0)
    out["code"] = out["code"].map(normalize_code)
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["date"])
    out["direction"] = (out["net_ratio"] >= 0).map({True: 1.0, False: -1.0})
    out["strength"] = (0.3 + 0.5 * (out["net_ratio"].abs() / 10.0).clip(0, 1)).clip(0, 1)
    out["category"] = "lhb"
    out["sub_type"] = "龙虎榜"
    out["source"] = src
    out = out.sort_values("strength").drop_duplicates(subset=["date", "code"], keep="last")
    return out[EVENT_COLUMNS]


def _norm_restricted(raw: pd.DataFrame, src: str = "akshare.stock_restricted_release_detail_em") -> pd.DataFrame:
    if raw is None or raw.empty:
        return _empty()
    code_c = _col(raw, "股票代码", "代码")
    date_c = _col(raw, "解禁日期", "上市日期", "解禁时间")
    ratio_c = _col(raw, "占总股本比例", "解禁股数占总股本比例", "占流通股比例")
    if not (code_c and date_c):
        logger.warning("解禁字段未识别，跳过。columns=%s", list(raw.columns))
        return _empty()
    df = raw[[c for c in [code_c, date_c, ratio_c] if c]].copy()
    out = pd.DataFrame({"code": df[code_c], "date": df[date_c]})
    out["ratio"] = pd.to_numeric(df[ratio_c], errors="coerce").fillna(1.0) if ratio_c else 1.0
    out["code"] = out["code"].map(normalize_code)
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["date"])
    out["direction"] = -1.0
    out["strength"] = (out["ratio"] / 20.0).clip(0.1, 1.0)
    out["category"] = "restricted_release"
    out["sub_type"] = "限售解禁"
    out["source"] = src
    out = out.sort_values("strength").drop_duplicates(subset=["date", "code"], keep="last")
    return out[EVENT_COLUMNS]


def _norm_dividend(raw: pd.DataFrame, src: str = "akshare.stock_fhps_em") -> pd.DataFrame:
    if raw is None or raw.empty:
        return _empty()
    code_c, date_c = _col(raw, "代码"), _col(raw, "预案公告日", "最新公告日期")
    yield_c = _col(raw, "现金分红-股息率")
    bonus_c = _col(raw, "送转股份-送转总比例")
    if not (code_c and date_c):
        return _empty()
    out = pd.DataFrame({"code": raw[code_c], "date": raw[date_c]})
    out["div_yield"] = pd.to_numeric(raw[yield_c], errors="coerce").fillna(0.0) if yield_c else 0.0
    out["bonus"] = pd.to_numeric(raw[bonus_c], errors="coerce").fillna(0.0) if bonus_c else 0.0
    out["code"] = out["code"].map(normalize_code)
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["date"])
    # 股息率列口径为小数（0.0125 = 1.25%），统一换算成百分数
    dy_pct = out["div_yield"] * 100.0
    out["direction"] = 1.0
    out["strength"] = ((dy_pct / 5.0).clip(0.1, 1.0) + (out["bonus"] > 0).astype(float) * 0.2).clip(0, 1)
    out["category"] = "dividend"
    out["sub_type"] = "分红送转"
    out["source"] = src
    out = out.sort_values("strength").drop_duplicates(subset=["date", "code"], keep="last")
    return out[EVENT_COLUMNS]


def _norm_management_change(raw: pd.DataFrame, src: str = "akshare.stock_hold_management_detail_em") -> pd.DataFrame:
    if raw is None or raw.empty:
        return _empty()
    code_c = _col(raw, "股票代码", "代码")
    date_c = _col(raw, "变动日期", "公告日期")
    shares_c = _col(raw, "变动股数", "增减股数")
    if not (code_c and date_c and shares_c):
        logger.warning("高管增减持字段未识别，跳过。columns=%s", list(raw.columns))
        return _empty()
    out = pd.DataFrame({"code": raw[code_c], "date": raw[date_c], "shares": raw[shares_c]})
    out["shares"] = pd.to_numeric(out["shares"], errors="coerce")
    out = out.dropna(subset=["shares", "date"])
    out["code"] = out["code"].map(normalize_code)
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["date"])
    out["direction"] = (out["shares"] > 0).map({True: 1.0, False: -1.0})
    out["strength"] = 0.3
    out["category"] = "management_change"
    out["sub_type"] = "高管增减持"
    out["source"] = src
    out = out.groupby(["date", "code"], as_index=False).agg(
        direction=("direction", "last"), strength=("strength", "max"), sub_type=("sub_type", "last"),
        category=("category", "last"), source=("source", "last"),
    )
    return out[EVENT_COLUMNS]


class EventFetcher:
    def __init__(self, src: AkshareSource, start: str, end: str):
        self.src = src
        self.start = start
        self.end = end
        self.dir = Path(src.cache_dir) / "events"

    def _cached(self, name: str, builder) -> pd.DataFrame:
        path = self.dir / f"{name}.parquet"
        meta_path = path.with_suffix(".meta.json")
        covered = False
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                covered = meta.get("start", "9999") <= self.start and meta.get("end", "0000") >= self.end
            except Exception:  # noqa: BLE001
                covered = False
        if covered:
            cached = _read_table(path)
            if cached is not None and len(cached):
                cached["date"] = cached["date"].astype(str)
                return cached[(cached["date"] >= self.start) & (cached["date"] <= self.end)]
        logger.info("拉取事件数据: %s", name)
        try:
            df = builder()
        except Exception as exc:  # noqa: BLE001
            logger.warning("事件 %s 拉取失败: %s", name, exc)
            return _empty()
        if df is None or not len(df):
            logger.warning("事件 %s 为空", name)
            return _empty()
        df = df[(df["date"] >= self.start) & (df["date"] <= self.end)]
        _write_table(df, path)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({"start": self.start, "end": self.end}, ensure_ascii=False), encoding="utf-8")
        return df

    def fetch_all(self, force: bool = False, include_management_change: bool = False) -> pd.DataFrame:
        if force:
            for p in self.dir.glob("*.parquet"):
                p.unlink()
        periods = _quarter_ends(self.start, self.end)
        frames = []
        frames.append(self._cached("earnings_forecast", self._earnings_forecast))
        frames.append(self._cached("earnings_express", self._earnings_express))
        frames.append(self._cached("repurchase", self._repurchase))
        frames.append(self._cached("lhb", self._lhb))
        frames.append(self._cached("restricted_release", self._restricted))
        frames.append(self._cached("dividend", self._dividend))
        if include_management_change:
            frames.append(self._cached("management_change", self._management_change))
        non_empty = [f for f in frames if f is not None and len(f)]
        if not non_empty:
            return _empty()
        all_df = pd.concat(non_empty, ignore_index=True)
        if not len(all_df):
            return _empty()
        all_df["strength"] = all_df["strength"].astype(float).clip(0, 1)
        all_df["direction"] = all_df["direction"].astype(float)
        return all_df.drop_duplicates(subset=["date", "code", "category", "sub_type"]).reset_index(drop=True)

    def _earnings_forecast(self) -> pd.DataFrame:
        frames = []
        for p in _quarter_ends(self.start, self.end):
            try:
                raw = self.src._call(self.src.ak.stock_yjyg_em, date=p, what=f"stock_yjyg_em {p}")
                frames.append(_norm_earnings_forecast(raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("业绩预告 %s 失败: %s", p, exc)
        return pd.concat(frames, ignore_index=True) if frames else _empty()

    def _earnings_express(self) -> pd.DataFrame:
        frames = []
        for p in _quarter_ends(self.start, self.end):
            try:
                raw = self.src._call(self.src.ak.stock_yjkb_em, date=p, what=f"stock_yjkb_em {p}")
                frames.append(_norm_earnings_express(raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("业绩快报 %s 失败: %s", p, exc)
        return pd.concat(frames, ignore_index=True) if frames else _empty()

    def _repurchase(self) -> pd.DataFrame:
        raw = self.src._call(self.src.ak.stock_repurchase_em, what="stock_repurchase_em")
        return _norm_repurchase(raw)

    def _lhb(self) -> pd.DataFrame:
        frames = []
        for s, e in _quarters(self.start, self.end):
            try:
                raw = self.src._call(
                    self.src.ak.stock_lhb_detail_em, start_date=s, end_date=e, what=f"stock_lhb_detail_em {s}"
                )
                frames.append(_norm_lhb(raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("龙虎榜 %s 失败: %s", s, exc)
        return pd.concat(frames, ignore_index=True) if frames else _empty()

    def _restricted(self) -> pd.DataFrame:
        frames = []
        for s, e in _years(self.start, self.end):
            try:
                raw = self.src._call(
                    self.src.ak.stock_restricted_release_detail_em,
                    start_date=s,
                    end_date=e,
                    what=f"stock_restricted_release_detail_em {s}",
                )
                frames.append(_norm_restricted(raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("限售解禁 %s 失败: %s", s, exc)
        return pd.concat(frames, ignore_index=True) if frames else _empty()

    def _dividend(self) -> pd.DataFrame:
        frames = []
        for p in _quarter_ends(self.start, self.end):
            try:
                raw = self.src._call(self.src.ak.stock_fhps_em, date=p, what=f"stock_fhps_em {p}")
                frames.append(_norm_dividend(raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("分红送转 %s 失败: %s", p, exc)
        return pd.concat(frames, ignore_index=True) if frames else _empty()

    def _management_change(self) -> pd.DataFrame:
        try:
            raw = self.src._call(
                self.src.ak.stock_hold_management_detail_em, what="stock_hold_management_detail_em"
            )
            return _norm_management_change(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("高管增减持失败: %s", exc)
            return _empty()
