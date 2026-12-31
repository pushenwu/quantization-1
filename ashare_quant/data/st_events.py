"""ST 状态数据：优先 baostock 每日 isST（真实状态字段），缓存缺失/不可用时可用
交易所公告（巨潮资讯全文检索）按披露日重建的 PIT ST 状态作为替代口径。

设计要点：
  - baostock 每日 isST 缓存：空结果/查询失败绝不写缓存；区间按“覆盖”判断而非精确相等；
  - 公告重建：检索“实施退市风险警示 / 实施其他风险警示 / 撤销退市风险警示 / 撤销其他风险警示”
    等公告，剔除“申请/可能/进展/提示”等非生效公告；实施按公告日生效（保守），
    撤销按公告日后 3 个交易日生效（保守，避免提前解禁）。
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("ashare_quant.st_events")

ST_SEARCH_TERMS = ["风险警示"]  # 统一检索“风险警示”，再用标题规则区分实施/撤销（覆盖“实施/实行/被实施/撤销”等措辞）
ST_RAW_COLUMNS = ["date", "code", "name", "title", "event_type", "source"]

_NON_EFFECTIVE = re.compile(r"申请|可能|进展|预计|问询|回复|不存在|更正|补充|摘要")
_HAS_IMPL = re.compile(r"(?:实施|实行).{0,10}风险警示|被(?:实施|实行).{0,10}风险警示")
_HAS_REMOVE = re.compile(r"撤销.{0,8}风险警示|撤销.{0,8}其他风险警示|撤销.{0,8}退市风险警示")
_CONTINUE = re.compile(r"继续实施|并实施|同时实施|仍实施")


def classify_st_title(title: str) -> str:
    """返回 'impl'（实施风险警示）、'remove'（撤销风险警示）或 'other'。"""
    t = title or ""
    if _NON_EFFECTIVE.search(t):
        return "other"
    has_rm = bool(_HAS_REMOVE.search(t))
    has_im = bool(_HAS_IMPL.search(t))
    if has_rm:
        # 只有“撤销一种的同时继续/并实施另一种”才仍为 ST；单纯“撤销对……实施的风险警示”是解除
        if _CONTINUE.search(t) or re.search(r"撤销.{0,24}(?:并|同时|且)(?:实施|被实施)", t):
            return "impl"
        return "remove"
    if has_im:
        return "impl"
    return "other"


def _strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


def fetch_st_events(cache_dir: Path, start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    import requests

    out_dir = Path(cache_dir) / "st_events"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "events.parquet"
    meta_path = out_dir / "events.meta.json"
    coverage = f"{start}_{end}"
    if not refresh and out_path.exists() and meta_path.exists():
        try:
            cov = str(json.loads(meta_path.read_text(encoding="utf-8")).get("coverage", ""))
            lo, hi = cov.split("_", 1)
            if lo <= start and hi >= end:
                df = pd.read_parquet(out_path)
                df["date"] = pd.to_datetime(df["date"])
                return df
        except Exception:  # noqa: BLE001
            pass
    url = "http://www.cninfo.com.cn/new/fulltextSearch/full"
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn/"})
    rows: list[dict] = []
    for kw in ST_SEARCH_TERMS:
        page = 1
        total_pages = 1
        while page <= total_pages:
            params = {
                "searchkey": kw, "sdate": start, "edate": end, "isfulltext": "false",
                "sortName": "pubdate", "sortType": "desc", "pageNum": page, "pageSize": 30,
            }
            data = None
            last_exc = None
            for attempt in range(4):
                try:
                    data = sess.get(url, params=params, timeout=25).json()
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    time.sleep(1.5 * (attempt + 1))
            if data is None:
                raise RuntimeError(f"cninfo ST 检索失败 {kw} p{page}: {last_exc}")
            if page == 1:
                total_pages = int(data.get("totalpages") or 1)
                logger.info("cninfo ST 关键词「%s」%s~%s 共 %s 条 / %d 页", kw, start, end, data.get("totalRecordNum"), total_pages)
            anns = data.get("announcements") or []
            if not anns:
                break
            for a in anns:
                code = str(a.get("secCode") or "")
                ts = a.get("announcementTime")
                if not re.fullmatch(r"\d{6}", code) or ts is None:
                    continue
                title = _strip_tags(str(a.get("announcementTitle") or ""))
                et = classify_st_title(title)
                if et == "other":
                    continue
                dt = pd.to_datetime(int(ts), unit="ms", utc=True).tz_convert("Asia/Shanghai")
                rows.append({
                    "date": dt.strftime("%Y-%m-%d"), "code": code,
                    "name": str(a.get("secName") or ""), "title": title,
                    "event_type": et, "source": f"cninfo:{kw}",
                })
            page += 1
            time.sleep(0.1)
    ev = pd.DataFrame(rows, columns=ST_RAW_COLUMNS)
    if len(ev):
        ev["date"] = pd.to_datetime(ev["date"])
        ev = ev.sort_values(["date", "code", "event_type"]).drop_duplicates(["date", "code", "event_type", "title"]).reset_index(drop=True)
    ev.to_parquet(out_path, index=False)
    meta_path.write_text(json.dumps({"coverage": coverage, "rows": int(len(ev))}, ensure_ascii=False), encoding="utf-8")
    return ev


def build_st_daily_from_events(
    events: pd.DataFrame,
    dates: pd.DatetimeIndex,
    codes: list[str],
    removal_delay_days: int = 3,
) -> tuple[pd.DataFrame, dict]:
    """按公告事件重建 date × code 的 PIT ST 面板。

    实施事件：公告日（d）当日起视为 ST（保守）；撤销事件：公告日后第 removal_delay_days 个交易日起解除（保守）。
    """
    dates = pd.DatetimeIndex(dates)
    vals = np.zeros((len(dates), len(codes)), dtype=bool)
    code_pos = {str(c): i for i, c in enumerate(codes)}
    stats = {"events": 0, "impl": 0, "remove": 0, "st_stock_days": 0, "codes_with_st": 0}
    if events is None or not len(events):
        return pd.DataFrame(vals, index=dates, columns=codes), stats
    ev = events.copy()
    ev["date"] = pd.to_datetime(ev["date"])
    ev = ev.sort_values(["code", "date"])
    for code, g in ev.groupby("code"):
        j = code_pos.get(str(code))
        if j is None:
            continue
        state = False
        start_i = 0
        for row in g.itertuples(index=False):
            i = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(row.date)), side="left"))
            if i >= len(dates):
                continue
            is_impl = row.event_type == "impl"
            if is_impl and not state:
                state = True
                start_i = i
                stats["impl"] += 1
            elif (not is_impl) and state:
                # 撤销：再延迟 removal_delay_days 个交易日生效（保守）
                i_eff = min(i + int(removal_delay_days), len(dates))
                vals[start_i:i_eff, j] = True
                state = False
                stats["remove"] += 1
        if state:
            vals[start_i:, j] = True
            stats["impl"] += 1
    stats["events"] = int(len(ev))
    stats["st_stock_days"] = int(vals.sum())
    stats["codes_with_st"] = int((vals.any(axis=0)).sum())
    return pd.DataFrame(vals, index=dates, columns=codes), stats


def load_st_events(cache_dir: Path, start: str, end: str) -> pd.DataFrame:
    p = Path(cache_dir) / "st_events" / "events.parquet"
    if not p.exists():
        return pd.DataFrame(columns=ST_RAW_COLUMNS)
    ev = pd.read_parquet(p)
    if not len(ev):
        return ev
    ev["date"] = pd.to_datetime(ev["date"])
    ev["event_type"] = ev["title"].map(classify_st_title)
    ev = ev[ev["event_type"] != "other"]
    ev = ev[(ev["date"] >= pd.Timestamp(start)) & (ev["date"] <= pd.Timestamp(end))].reset_index(drop=True)
    return ev
